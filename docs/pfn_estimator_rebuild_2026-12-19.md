# Rebuilding the study estimator

Use the [prediction guide](../scripts/estimator_lab/README.md) to try the model without retraining it. This page walks through a fresh fit from the synthetic Stream C training corpus and independently simulated studies. The estimator requires neither gold treatment effects nor named feature annotations to learn. The diagrams, diagnostics and comparisons are separate from these commands.

## Inputs and environment

Run from the repository root with the Python dependencies in [pyproject.toml](../pyproject.toml). Start with a clean local `lab` directory. Provide the existing mixed-writer **training** cache under `lab/rich_arrays` and its raw note directories under `lab/text`. The patient order and cohort keys must match. For the selected text model the required files are the manifest, the training cohort index, the training patient IDs and the corresponding note files. The [split](../scripts/estimator_lab/history.py) keeps twelve cancer families out of fitting, including relatives of all development and confirmation cohorts. The synthetic chart files stay outside Git.

Use a single thread for each worker. A CUDA GPU is convenient for the note reconstruction model. The simulated studies, regression fits and final combination training can all run on CPU.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p lab/history
~~~

## Learn a representation of chart histories

The reader learns its vocabulary on the auxiliary records and applies it to every eligible record. Training a neural network to predict one portion of the history from another teaches it features that can be measured repeatedly. The full history also contributes a reconstruction loss. The final rotation uses the associations of learned directions with the words of the auxiliary histories. A second sample of auxiliary charts estimates how common a pattern is in general. The [reading protocol](pfn_estimator_note_reader_2026-12-18.md) describes how that reference supports local vocabulary discovery.

~~~bash
python -m scripts.estimator_lab.text_inputs -1
python -m scripts.estimator_lab.text_inputs 0 --parts 1
python -m scripts.estimator_lab.cross_stream lab/history/scale128 \
    --dim 128 --hidden 384 --epochs 32 --text 1 --numeric 1 --dropout .12
python -m scripts.estimator_lab.directions scale128 --metrics logcosh
python -m scripts.estimator_lab.discovery_inputs -1
~~~

The `-1` here selects learning the vocabulary or its reference distribution. There is no study response file supplied to these commands. The encoder learns from **the words of the history**, including numbers that appear in the notes. Clinical concepts, their state labels and their causal roles are absent from the loss. It can learn patterns that have little to do with disease, which is one reason to test it on new cancers.

## Learn to estimate outcomes across studies

The second training set is independent of the charts. It contains 16,384 diverse simulated studies and 6,144 more designed to probe limited treatment support. Both have a context with only factual outcomes. A second, independently randomized group supplies one observed response per patient for learning how to combine estimators. The [objective](pfn_estimator_training_2026-12-18.md) converts the observations to cross-products for the two arm means and their difference.

Each of these two loops can run in a separate terminal. Running different part numbers in parallel reduces wall time. Each worker saves blocks of eight. If interrupted, run the same command to validate and skip saved blocks.

~~~bash
for part in {0..7}
do
    python -m scripts.estimator_lab.broad_factual "$part" --parts 8 --count 16384
done
for part in {0..3}
do
    python -m scripts.estimator_lab.support_factual "$part" --parts 4 --count 6144
done
~~~

Fit the neural combination of the 14 study estimators. Only studies with adequate empirical follow-up in each arm are retained for RMST. Training and stopping use disjoint studies. The empirical check on follow-up is necessary for this implementation and cannot establish absence of informative censoring.

~~~bash
python -m scripts.estimator_lab.fit lab/broad lab/robust_16384_6144.npz \
    --broad --count 16384 --limited-root lab/support --limited-count 6144 --supported-only
~~~

Apply the [evidence adjustment](pfn_estimator_guard_2026-12-19.md) to binary outcomes. Its strength depends on the balance and predictability of treatment assignment in each new study. The continuous and survival channels keep their learned weights.

~~~bash
python -m scripts.estimator_lab.shrink lab/robust_16384_6144.npz --overlap --residual --by-endpoint 1 0 0
~~~

## Assemble a model

The bundle contains the reader, its rotation, the background term reference and the combination weights. It has no patient data files. The model loader checks component hashes on load. Transfer it from a trusted source together with its independent release digest.

~~~bash
python -m scripts.estimator_lab.bundle lab/release lab/robust_16384_6144_or100_0_0.npz \
    --encoders lab/history/scale128.pt \
    --orientation lab/history/scale128_words_logcosh.npz \
    --background lab/local/base.npz --local-width 24 --visit-groups 12
sha256sum lab/release/model.json
~~~

To check the complete pipeline, use `model=lab/release` in the [worked example](../scripts/estimator_lab/README.md). Re-training a neural encoder can give different floating point values on different hardware. A new bundle requires its own model identifier and evaluation. Do not transfer a released model's performance claims to a different fit.
