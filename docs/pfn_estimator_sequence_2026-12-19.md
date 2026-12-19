# Learning from every note in a patient's history

Can a model learn which short passages matter to a patient's prognosis or response without a list of clinical concepts? This experiment trains on the actual sequence of subwords and the dates of the documents. It uses only synthetic records. The reader has 704,960 trainable parameters and outputs 128 real numbers per patient. It runs independently for each patient and can be frozen for use in later studies.

## How the reader works

1. A [byte-pair tokenizer](../scripts/estimator_lab/raw_histories.py) learns subwords on auxiliary histories. Input to the [reader](../oci/note_learning/full_text.py) consists of these subword IDs, note boundaries, patient boundaries, and the date of each pretreatment note relative to treatment. The inputs omit identifiers, case labels, diagnoses from a table, treatment and response.
2. Two convolutional layers read a nine-subword neighborhood of every position in each note. The network learns 48 sets of attention weights and values. It pools all the positions in a note using the weighted averages and log totals of the weights. Multiple channels let different passages contribute to different parts of the representation.
3. A second network combines each note with the logarithm of one plus its age in days, then pools notes with 128 more learned sets of attention weights and values. A final projection and normalization produce the patient features.
4. During pretraining a linear output layer consumes those features. Its errors on a collection of [randomized trial outcomes](pfn_estimator_trial_reader_2026-12-19.md) propagate through both sets of attention, down to the subwords themselves. We discard the trial output layer when applying the reader to a new study.

The word neighborhood limits how much syntax the model can exploit. Two adjacent numbers in a long table may refer to very different things. The second pooling operation can encode the relative importance of recent and older findings, but can also lose the order of conflicting statements. Attention weights do not identify confounders or establish which finding caused a change in response.

### Memory and numerical behavior

Each token contributes exactly once. We tile long documents into 128 positions at a time for computation, providing four neighbors on either side within the document. Padding outside the note has zero embedding. Processing a larger or smaller tile therefore supplies each center with the same neighborhood. Evidence from each tile is summed before any within-note normalization. This makes exact partitioning possible without truncating a patient or taking a random sample of notes. The [tests](../tests/test_estimator_full_text.py) exercise different tile sizes, record ordering, complete isolation across patients, padding and the gradient reaching the language and time inputs.

Dropout of 0.12 is applied to the final patient vector only during training. At inference every coordinate is retained. Long reductions use FP32. The GPU experiment uses BF16 for supported operations. Floating point reduction order and device kernels can affect the last digits. The reader represents an empty history with missing values. Training and the comparison below require nonempty histories.

## What would count as progress

We compare with the [subword count model](pfn_estimator_trial_reader_2026-12-19.md) on identical auxiliary tasks and partitions. One randomized response per patient and trial supplies unbiased targets for a normalized midpoint and an arm difference. With $Z$ denoting either noisy target, the score for a prediction $f$ is the mean of $f^2-2fZ$. Smaller is better, with zero meaning the constant prediction of zero on this scale. The subtraction of the common $Z^2$ term allows negative scores. Select the epoch minimizing the validation midpoint score plus half the contrast score. Train for at most 14 epochs with early stopping after three epochs without a new minimum.

This selection is a test of learning on new **patients** in the same trials. It can reward learning the cancer family or documentation practice. For transfer we examine new **diseases** and **response functions**. A decoder uses simulated findings only to measure what the frozen reader retained. A separate [linear information estimate](pfn_estimator_information_2026-12-19.md) measures potential usefulness for personalization. The decisive test is new treatment estimation from one factual outcome per context patient, with the same patient records and laws across readers. Patient, average and arm estimates can move in different directions.

The initial 15-cohort pilot uses 19,964 auxiliary patients to train, 2,349 for validation and 1,175 to normalize the endpoints. Assignment of patients to partitions is the same for every trial. The first development cohorts are breast and liver. We compare histories excluding the generated findings summary and a second version also excluding explicitly prescribed phrases. These deletions are experimental controls that are applied before tokenization. Treat both populations as development data.

## Pilot results

The auxiliary validation criterion continued improving through epoch 14, the last epoch of the pilot. The midpoint score was −.09279 and the difference score was −.08761. A constant estimate per trial already achieves −.06339 for the difference. These numbers do not establish transfer.

On breast and liver histories the linear probes recovered a mean $R^2$ of .483 for shared measurements and −.002 for disease-specific measurements. After deletion of the prescribed phrases the corresponding results were .480 and −.004. The estimated fraction of within-study effect variance recoverable linearly was 5.2%, 6.7% and 8.5% for binary, continuous and RMST with the ordinary inputs. After the additional deletions the estimates were 5.1%, 6.5% and 8.3%. The small change with the language intervention is also consistent with the model failing to learn cancer-specific concepts in the first place.

A [within-study loss](pfn_estimator_within_study_2026-12-19.md) helps with some of the general characteristics. A second experiment [orients these features across new trials](pfn_estimator_trial_axes_2026-12-19.md) to try to make the information easier to use.

## Reproduction

Follow the [sequence data recipe](pfn_estimator_neural_reader_2026-12-19.md) and prepare the [trial observations](pfn_estimator_trial_reader_2026-12-19.md). Use an empty output directory.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
indices=(0 1 2 3 4 5 6 7 8 10 11 12 13 16 17)
loc=lab/neural/conditioned
python -m scripts.estimator_lab.sequence_trials "$loc" --indices "${indices[@]}"
python -m scripts.estimator_lab.sequence_read "$loc/best.pt" "$loc/values" 0 1 --bf16
python -m scripts.estimator_lab.neural_information lab/neural/conditioned_info 0 1 \
    --models conditioned --views learned_sequence
~~~

The [training command](../scripts/estimator_lab/sequence_trials.py) checks identities and selects the best reader without saving any per-trial output weights. The [inference command](../scripts/estimator_lab/sequence_read.py) checks the vocabulary digest, reads the patient histories, and has no access to the auxiliary outcome file.
