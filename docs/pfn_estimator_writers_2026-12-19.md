# How much do treatment predictions depend on who writes the notes?

The same patient population may have records written in different styles. A text model can recognize the style in which it was trained, and struggle to interpret a new one. Or the model may measure the patient well, but the treatment regression may still struggle when the records of the people used to estimate effects and the new patients look different. We can cross these two sources of variation with a third, the writer behind the new patient histories.

## Design

The synthetic Stream C training corpus used Gemma and Nemotron. The [routing code](../scripts/estimator_lab/coverage.py) uses the patient identifier and the run seed to reconstruct which writer was assigned to that person's history. Both writers received instructions from the same system. The assignment was made before the QC process, so retained histories can still differ systematically. The shared byte-pair vocabulary was already fitted on unlabelled auxiliary histories from both writers. This experiment holds out writers **from the supervised encoder training and projection**. It does not withhold all text from one writer from the tokenizer.

### Reader learning

* Match numbers per auxiliary cohort using the smaller writer group, rounded down to an even number. Train three [neural models](../scripts/estimator_lab/writer_fit.py) from the same random initialization. Each sees 42,134 people. One uses Gemma histories, one uses Nemotron histories, and one uses equal numbers of both writers in each cohort. The mixed condition reuses some of the same patients.
* Of the 42,134, set aside 2,105 people for scaling, train on 35,816 and select the epoch on 4,213. Use [parallel trial supervision](pfn_estimator_parallel_2026-12-19.md) from 3,072 fair randomized studies. Compute the standardized responses, paired directions and epoch selection separately for each population. The network receives the subwords and dates of the notes after removal of the repeated summary. Neither the patient ID nor the writer is a model feature.
* Use 1,536 different trials for the [projection](../scripts/estimator_lab/writer_read.py) into sparse coordinates, again using only that reader's historical people. A new patient receives a feature vector from one frozen reader. This comparison omits the local vocabulary adjustment to isolate the learned shared representation.

### Treatment assessment

Use the [same development studies](../scripts/estimator_lab/clean_panel.py) in six other cancer cohorts. Each has a null, a disease-specific modifier, a laboratory interaction, a timing interaction and a three-way interaction for each of three endpoints. The study generator works before the split by writer. All patients of either writer in a given study share its mechanism. We retain 2,000 context and 224 query patients per writer in each cancer, in the original randomized row order.

For each historical reader, the [assessment](../scripts/estimator_lab/writer_eval.py) crosses the writer of the treatment context with the writer of the new patient notes. Give the fixed treatment estimator one context group at a time. Estimate both potential outcome means for the two groups of query patients and score each group separately. Thus one can switch the context writer while keeping the query patients identical. There are two writing conditions. One uses the notes as above. The other deletes prescribed sentences using a separate intervention on the data generation inputs. That intervention can remove the only evidence of a relevant measurement. It is never part of reader training or prediction.

We compare three supervised readers. A fourth condition supplies a shuffled table of recorded variables with no names or roles, showing the results with more direct measurements. A fifth uses the two marginal arm estimates. In each cell the same patients, treatments, responses and censoring apply across the five methods. The three reader fits also differ in the people used to learn them, with a single initialization seed. The comparison describes these two related synthetic sources. It cannot isolate an arbitrary change of hospital, writing conventions or patient population.

## Reproduction

With the [raw tokens](pfn_estimator_sequence_2026-12-19.md), synthetic histories and independent trial arrays prepared, run the following in a fresh working directory.

~~~bash
python -m scripts.estimator_lab.writer_fit "$CORPUS" counts lab/writers
for source in gemma nemotron mixed; do
    python -m scripts.estimator_lab.writer_fit "$CORPUS" "$source" "lab/writers/$source"
    python -m scripts.estimator_lab.writer_read "$CORPUS" "$source" --bf16
done
for group in develop indirect; do
    python -m scripts.estimator_lab.writer_eval "$CORPUS" lab/writers/comparison {0..5} --group "$group"
done
python -m scripts.estimator_lab.writer_eval "$CORPUS" lab/writers/comparison {0..5} --report lab/writers/results
~~~

Use `individual.csv` for each historical reader, context writer and query writer. In `overall.csv` the label `context` means historical training on the same writer as the study context. The label `other` means historical training on the other writer. A `different` shift means the query writer differs from the context writer.
