# Do numerical features have to appear in historical trial questions?

Development experiment on synthetic oncology histories · December 20, 2026

A reader can learn what matters in its training trials. In a new study a laboratory value might matter for the first time. Good performance on a new interaction involving a familiar measurement would leave open how the reader handles a new measurement. This experiment changes which measurements the **historical simulator** may use. It keeps the notes, dates and study patients intact. All studies here use the six development populations, separate from the [reserved comparison](pfn_reserved_histories_2026-12-19.md).

## The intervention

Make three sets of historical questions for the same people. The first uses all 78 documented pretreatment fields, as in the [numeric study](pfn_numeric_transfer_2026-12-19.md). The second removes 22 fields before missing-value processing or any task draws. These include the laboratory readings, their changes and derived bands, height, weight, weight change and a summary of frailty. In particular, creatinine, change in weight and hemoglobin cannot enter these questions by name, value or missingness. The third removes 22 *other* fields, including comorbidities, social factors and utilization. It tests whether losing the same number of unrelated inputs causes a similar problem. The [exact lists](../scripts/estimator_lab/omit_history.py) occur in the simulator alone. The reader and treatment estimator have no list of fields or variable roles.

All three sets use the same budgets, seed schedules and task generator. Removing columns changes the actual random functions and the probability of drawing a retained variable. These are three different mixtures of historical trials. They need not have equal signal in text. For example, a patient with poor kidney function might also have a diagnosis recorded elsewhere. The omitted measurements can be inferred indirectly. A [test](../tests/test_omit_history.py) checks that changing the omitted values and their missingness arbitrarily leaves the historical assignments and responses identical.

## Which learning stage needs those questions?

The sequence reader sees text, dates, contextual vectors at masked numbers and, in the exact condition, the numeric values. Its learning procedure has two stages.

1. The encoder learns from a target computed on 84,945 historical people using 3,072 simulated randomized questions. It predicts measurements that repeat across two independent panels of observed responses. For this comparison the sequence model is fit on a fixed quarter sample of the historical people, with 18,160 training patients, 2,155 for model choice and 1,081 separate reference patients.
2. A further 1,536 independently drawn questions organize the 128-dimensional encoder output into 80 directions. The fitting uses the same quarter sample except for reference patients. Fit all projections at the first common penalty giving 80 directions in the sequence .15, .12, .10, .08. No scores on new studies enter this choice.

There is one assigned treatment and one observed response per historical trial per patient. The same patients contribute to many synthetic questions, a [substantial advantage](pfn_trial_exposure_2026-12-19.md). All readers get the same [64 local word features](pfn_unlabeled_words_2026-12-19.md) fitted without treatment supervision. All simulations in a new study give the estimator only the study covariates and a single assigned treatment and factual outcome per context patient.

The main comparison removes the quantities from both stages of learning, with a separate measurement of the effect of omitting the other block. Also omit quantities in just one stage at a time. Compare with matched readers trained and applied with the exact amount input zeroed. In the final two conditions give the full and quantity-excluded readers the additional [32 trajectories discovered from the text](pfn_unseen_trajectories_2026-12-19.md). These trajectories use no trial labels and are estimated without structured records. They increase the input width from 144 to 272.

## What to check

First measure how well the resulting features preserve creatinine, weight change and hemoglobin and the corresponding products in the development questions. Only the diagnostic regressions know which measurements to reconstruct. Supply no diagnostic predictions to the treatment models. Also check a cancer-specific finding as a comparator.

Then use the same 4,096 context and 512 new patients per cohort, the same treatment assignments, outcomes and targets, and the same fitted combination network in all nine conditions. Look at error in each arm, by-arm calibration and ATE and CATE error for each endpoint. Check the laboratory pair, change over time and three-factor questions separately. The first two involve creatinine and weight change. Hemoglobin contributes to the third, as well as to prognosis and treatment selection in all five questions. A change in the reader can therefore affect even the questions with constant effects.

The hypothesis is that numerical recovery and arm predictions will be sensitive to removing numerical supervision. The effect on CATE may be small where even the complete supervision did little to recover an interaction. Investigate whether retaining dates and amounts in a separate unsupervised pathway helps when the historical trials provide little guidance. A positive result would motivate a new independent evaluation.

## Reproduction

The controls reuse the quarter-size [trained heads](pfn_numeric_transfer_2026-12-19.md) and their preprojection features. Use the same raw history caches and an uncompressed, memory-mapped copy of the auxiliary data. The [separate projection step](../scripts/estimator_lab/reproject_history.py) checks that all fits used the same people and schedule and verifies the two complete-data projections against their archived values at the original penalty. The projection names `encoder` and `axes` indicate the one stage that **retains** supervision involving the quantities.

~~~bash
w=lab/reader_work
d="$w/excluded"
for block in quantity other; do
    h="$d/$block"
    python -m scripts.estimator_lab.omit_history "$h" "$block"
    python -m scripts.estimator_lab.parallel_targets "$h/canonical.npz" --trials "$h/parallel.npz"
    for kind in pfn masked; do
        if [[ "$block" == other && "$kind" == masked ]]; then continue; fi
        opts=(--labels "$h/canonical.npz" --mapped)
        python -m scripts.estimator_lab.pfn_learn "$cache" "$h/$kind" "$kind" "${opts[@]}" --bf16
        python -m scripts.estimator_lab.pfn_read "$cache" "$h/$kind" {0..5} "${opts[@]}" \
            --other "$h/other.npz" --penalty .15
    done
done
python -m scripts.estimator_lab.reproject_history "$d"
views=(view_{intact,intact_hidden,omitted,omitted_hidden,other,encoder,axes}+view_unlabeled_phrase
       view_{intact,omitted}+view_unlabeled_phrase+view_cut)
study=(python -m scripts.estimator_lab.reader_panel "$d/dev" {0..5} --views "${views[@]}")
inputs=(--paths "$d/values/develop" "$w"/{tree/values/develop,foreground/develop})
"${study[@]}" "${inputs[@]}" --probes
"${study[@]}" --probes --report "$d/probes"
"${study[@]}" "${inputs[@]}"
"${study[@]}" --report "$d/summary"
~~~
