# Combining transferable patient information with local language

This is an experimental fully learned reader for unstructured histories. It addresses two problems that emerged on the breast and liver development cohorts. A reader trained on other cancer families may know nothing about the vocabulary of a new cancer. On the other hand, in just one small study many features about laboratory values or timing can be difficult to discover from noisy outcomes.

## Inputs and learning

The reader accepts each patient's dated pretreatment text. It uses no clinical concept list, measurement names, number extraction, document type or identification of opposing expressions. An [auxiliary objective](pfn_estimator_trial_reader_2026-12-19.md) learns the part shared across studies, and [whole-history learning](pfn_estimator_context_reader_2026-12-19.md) supplies study-specific directions. The two representations are frozen before the study's treatment or outcome data become available.

* The shared representation has 128 coordinates learned by predicting observed randomized responses in 384 simulated trials. Use the linear projection followed by normalization from the 15-cohort experiment. Include word frequency and elapsed time. The full history contributes. Distinct clinical terms are represented by a sequence of potentially shared subwords.
* The study representation has 64 coordinates. Learn a second byte-pair vocabulary on the context documents. Fit principal components with a variance penalty estimated on four auxiliary cohorts. Use the leading 64 directions of the 128-dimensional fit to limit the total number of measurements.
* Center, whiten and rotate the two blocks separately using only context inputs. Whiten by dividing each retained principal direction by its observed standard deviation. Drop directions with negligible variance relative to the strongest. Apply the [same approximate independent component rotation](../oci/estimator_lab/orient.py) to patients in each block. This can help concentration when clinical factors are non-Gaussian and approximately independent. A separate comparison uses the unrotated vectors, testing the importance of making the information easier to extract from one coordinate.

The join key is used only for row alignment. The [composition code](../scripts/estimator_lab/combine_learned.py) never sees measurements, role labels, the generator, or the assignments. An evaluator compares the vectors with recorded clinical information. A different routine fits both potential outcome regressions on the factual study and scores patient-level treatment differences using the same frozen [treatment estimator](../research_models/study_effects/README.md) as the comparison reader.

## What the design cases showed

All percentages are approximate population linear information scores on the first two cancer cohorts. The fourth column measures the mean supervised out-of-patient $R^2$ on eight disease-specific characteristics per cohort. The fifth measures how easy those characteristics were to recover with just one coordinate. Select a single coordinate by absolute correlation in the context, then measure its absolute correlation in the query. This is separate from the prediction of treatment differences. The predeclared comparison of clinical estimates follows below.

| Wording | Reader | Binary / continuous / RMST information | Disease finding R² | Single coordinate correlation |
|---|---|---:|---:|---:|
| Usual | Local 64 only | 22.7 / 24.5 / 23.3 | .487 | .364 |
| Usual | Joint | 23.5 / 25.5 / 24.4 | .487 | .364 |
| Usual | Joint, rotated | 23.6 / 25.5 / 24.1 | .488 | .458 |
| Usual | Existing | 34.0 / 37.5 / 37.7 | .781 | .815 |
| Indirect | Local 64 only | 8.7 / 9.2 / 9.3 | .171 | .145 |
| Indirect | Joint | 13.3 / 13.9 / 13.4 | .163 | .151 |
| Indirect | Joint, rotated | 13.6 / 14.1 / 13.4 | .163 | .262 |
| Indirect | Existing | 9.8 / 10.9 / 14.6 | .088 | .212 |

After removal of the prescribed wording, rotation increased the average single-coordinate correlation. A linear model using the entire block should change little under a rotation of the same subspace. The downstream treatment model can still be sensitive to the orientation, especially when several measurements must be multiplied together.

## Decision before scoring treatment predictions

Choose the rotated joint model as the principal learned alternative. Compare to the unchanged reference with the same histories, assignments, factual outcomes and queries at each endpoint. Prioritize reporting the indirect wording condition, also including the ordinary pretreatment notes. Score both treatment arms, the patient difference, its average, calibration and the gain over assigning a common effect. Keep null cases in the denominator of the case count and report their false variation separately.

The first two populations informed the choices. Report their results separately from the other four development cancers. Those four have already appeared in other experiments and do not qualify as independent confirmation. The [frozen comparison](pfn_estimator_confirmation_2026-12-18.md) uses six other families and evaluates the original model, with no change to its protocol. This work cannot establish effectiveness in real EHRs.

## Reproduction

Use the trial-trained linear model in the [response recipe](pfn_estimator_trial_reader_2026-12-19.md) and the study-specific projection in the [context recipe](pfn_estimator_context_reader_2026-12-19.md). The inputs exclude the synthetic findings summary and separately remove explicit wording for the indirect condition. The trained inference network accepts whole supplied histories. Run each comparison in fresh output directories.

~~~bash
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
model=lab/neural/triallinear
vocab=lab/neural/combined/values
learned=lab/neural/joint
for group in develop indirect; do
    python -m scripts.estimator_lab.chart_words {0..5} --group "$group"
done
python -m scripts.estimator_lab.chart_read "$model/best.pt" "$model/values" {0..5} --device cuda
python -m scripts.estimator_lab.cohort_patterns "$vocab" {0..5} --background --segments
python -m scripts.estimator_lab.combine_learned "$model/values" "$vocab" "$learned/values" {0..5}
python -m scripts.estimator_lab.neural_information "$learned/info" {0..5} \
    --models joint --views learned_joint learned_joint_ica learned_local learned_local_ica
for id in {0..5}; do
    python -m scripts.estimator_lab.neural_panel "$learned/values" "$learned/scores" "$id" \
        --views learned_joint_ica --reference
done
for side in first transfer; do
    ids=(0 1)
    if [[ "$side" == transfer ]]; then ids=(2 3 4 5); fi
    python -m scripts.estimator_lab.neural_panel "$learned/values" "$learned/scores" "${ids[@]}" \
        --views learned_joint_ica --reference --report "$learned/$side"
done
~~~
