# Running the numeric note reader away from the research checkout

This archive adds a second way to read the same pretreatment notes. The main reader learns from the sequence of words and dates. The numeric branch learns from the actual numbers and their context. A separate, optional reader handles dated measurements in structured records.

All results in this project use simulated outcomes and records. Use the package for research only. The outputs are conditional mean estimates. Observational treatment contrasts require adequate measurement and control of confounding and treatment overlap. The restricted mean time calculation also depends on adequate follow-up and assumptions about censoring. Do not use predictions for treatment decisions.

## Make an archive

Use a trusted checkout of the research branch. Run this command from the repository root to package the trained heads, tokenizer, regression weights and prediction code.

~~~bash
python -m scripts.estimator_lab.portable_numbers study-numbers.zip
~~~

It defaults to the large history reader. To select another trusted, matching fit, give its directory with `--numbers`. By default, the four files of the local TinyOncBERT model must be supplied separately at prediction time. To make a self-contained archive on a machine that has this model, add `--backbone artifacts/tinyoncbert_6l_384d` to the build command. Only the four files listed in the numeric manifest are included. Neither form needs access to the simulation package or any historical patients at prediction time.

## Try the three outcomes on fictional histories

Add `--with-examples` when building the archive to include a small practice set. Its 80 study patients have invented measurements and artificial treatment and response patterns. Each input for the five new patients contains only pretreatment information. The example checks that a prediction works. Its size and recording patterns do not support an accuracy claim.

For a complete build, run this in the research checkout with the matching language model available locally.

~~~bash
python -m scripts.estimator_lab.portable_numbers study-numbers.zip \
    --backbone artifacts/tinyoncbert_6l_384d \
    --tagger research_models/learned_mentions --with-examples
~~~

After extracting a trusted copy, enter `learned_study`. In a Python environment with the project dependencies, run the following commands. All three use the CPU by default.

~~~bash
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -I run_numbers.py examples/notes.jsonl examples/new_notes.jsonl \
    binary.json --endpoint binary
python -I run_numbers.py examples/continuous.jsonl examples/new_combined.jsonl \
    continuous.json --endpoint continuous --series
python -I run_numbers.py examples/followup.jsonl examples/new_combined.jsonl \
    survival.json --endpoint rmst --horizon 365 --series
~~~

The first study uses dated notes including numbers. The other two also use a table and two structured measurement histories. For each new patient, `mu0` and `mu1` are predicted probabilities, expected response values or mean days alive through day 365. Subtracting `mu0` from `mu1` gives `cate`. The output's `ate` averages this difference over the five new patients. A higher response can be favorable or unfavorable depending on what the study counts. The examples use an arbitrary direction of response.

## Make predictions

On the destination machine, extract a trusted archive. Enter its `learned_study` directory. See `README.md` there for the study schema and the ordinary text and series readers. The numeric branch additionally needs the Python packages `transformers` and `safetensors` in the project environment. For the smaller archive, replace the example backbone path with the location of the matching model. For the self-contained archive omit the entire `--backbone` option.

~~~bash
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I run_numbers.py context.jsonl query.jsonl predictions.json \
    --endpoint binary --backbone /path/to/tinyoncbert_6l_384d
~~~

The code loads local files and checks them against the model manifest. This verifies consistency within a trusted package. It cannot establish who built the package.

* Include `notes` on every line. Each note contains `day_from_index` and `text`. Exclude all information unavailable at the decision. A patient can have missing notes. At least one study patient needs text.
* Use `--endpoint continuous` for continuous responses, or for example `--endpoint rmst --horizon 365` when the horizon is 365 in the units of recorded follow-up. Include an event indicator on each context line for RMST.
* Add `--series` if both files contain dated structured measurements under `series`. These require the same channel identifiers and units as the series reader. Numeric values in the text need no named fields.
* Use `--device cuda` for a CUDA device. Lower `--patients` and `--block` to reduce memory use during language encoding. Defaults are 16 patients per batch and 384 chunks per language model call. The statistical treatment fitting also needs CPU time and memory.
* Keep all input and output files on systems approved for the data. Supply an unused path for the predictions. Access permissions on the new file exclude group and other users on POSIX systems.

Each output row includes the patient ID, `mu0`, `mu1` and `cate`, the second prediction minus the first. The top-level `ate` averages that difference over the requested patients. A positive difference can be beneficial or harmful depending on the outcome. Inspect the counts of missing and truncated records, the series matches if applicable, and the model identities. A numerical mention can refer to a historical measurement, a dose, a reference range or something else. The number of mentions is not a measure of accuracy.

## Optional time features

Pass `--tagger research_models/learned_mentions` when building the archive to include the small measurement classifier. At prediction time add `--time-features curves` for patient-specific levels, trends, curvature and scatter, or `--time-features modes` for patterns learned from relative visit order and elapsed time. Both are research options. The default remains the reader without this additional step.

With `--series`, this step uses the supplied measurement series and does not need the classifier. Without `--series`, it groups amounts using the language surrounding the masked numbers. In both cases it selects at most 32 channels with at least four dates each for at least 12% of the study sample. The output's `time_features` section reports support. When `status` is `insufficient_repeats`, prediction proceeds without the extra features. The input holder is responsible for consistent units and for excluding information unavailable at treatment assignment.

### How sensitive is the result to including the trajectories?

For either option, supply `--time-weight 0.5` to average the original and expanded estimates under each treatment. You can request any number from 0 to 1, where 1 uses only the expanded predictions. With `--time-weight adaptive`, the weight comes from the extra associations between the trajectories, treatment and observed response in the context. The weight is a modeling choice. It does not give the probability that a treatment will help.

~~~bash
python -I run_numbers.py context.jsonl query.jsonl comparison.json \
    --endpoint binary --backbone /path/to/tinyoncbert_6l_384d \
    --time-features curves --time-weight 0.5
~~~

The extra option fits both study models from a single reading of the notes. The `time_weight` section in the JSON shows the requested and applied weights, both unblended average effects, and how much the patient effects differ between the two fits. These differences measure sensitivity to a representation choice. Sampling uncertainty requires a separate analysis. If the study has no qualifying time series, the applied weight is zero and the estimator fits the base once. With order averaging it combines the two sets of predictions for each permutation before computing the reported spread. Omitting `--time-weight` retains the ordinary single fit.

## Stability in small studies

To use GPU neural encoders with the study-specific language fit on CPU, pass `--device cuda --cpu-local`. The setting fixes the device used to learn and apply the study vocabulary projection. It preserves the number of candidate features and can be combined with any `--local-fit` setting. CPU memory use and runtime can increase. The output records `local_device` when the option is present. On CPU this setting leaves the computation unchanged.

The treatment regressions still use the CPU. The shared neural readers, including the quantity model, continue to run on the requested device. They can themselves produce slightly different values across hardware or precision settings. Use identical code, model artifacts, processor settings and input ordering for a repeatable analysis. A fixed device alone cannot ensure individual predictions are robust.

The study learns some of its language features again using the context patients' text. In a small study one person can account for most of the variation in a feature. This can make the predicted treatment effect depend on hardware or row order. Specify `--local-fit` to check the effect of changing the number of these features.

| Setting | What happens to the study-specific language features |
|---|---|
| `original` | Fit the full set, as when the option is omitted. |
| `guarded` | Drop features where deleting one person removes at least a quarter of the variation. |
| `compact` | Limit the number fitted to the integer square root of the context size, then apply the same deletion check. |
| `shared` | Omit the study-specific language features. |

When you supply this option the JSON includes `local_support` with diagnostics from the context patients. The check acts on the extra language features only. It leaves the shared reader and measured quantities in place. It can discard real but uncommon signals. See [the comparison](pfn_local_stability_2026-12-20.md) for an example and the limits of this approach.

## Verification

I tested extraction to a separate directory, with the repository off the Python path, on the same 64 small fictional study histories and separate prediction histories. I included the structured series reader and three repetitions over patient order. Binary prediction with a bundled backbone and continuous prediction with an external local backbone each gave byte-identical files to the matching checkout command. Both files were created with mode 0600. On this checkout the archive with the matched language model was about 87.5 MiB and the smaller archive was about 6.8 MiB. Sizes depend on the selected files.

The exporter takes the inference definitions for the note-pooling operation, model configuration and temporal layers directly from the corresponding sources. It leaves out the surrounding training classes. The reader keeps the original PFN's text preprocessing, including code that recognizes date strings and note headings. Its numeric features use contextual embeddings, quantities and relative times. It also includes the ordinary learned readers and fitted regression weights. Byte equality on this example does not imply identical results across hardware, software versions or batch sizes.

A separate CPU check used 80 synthetic study histories with five notes each and five new patients. Both time options identified three anonymous channels and added 12 features per patient. With `curves`, the JSON from the isolated archive was byte-for-byte identical to the checkout's output. The archive with the tagger and without the backbone was about 7.1 MiB.

## Check of the complete package

I ran the three example studies offline on the CPU with the backbone, mention tagger and example data packaged together. The self-contained archive was about 88 MiB. All three produced five finite patient estimates. Each treatment difference matched the difference of its two arm predictions, and the reported average matched the mean of the five differences. The binary probabilities and restricted times fell within their natural bounds. A second binary run using smaller batches (`--patients 7 --block 29`) differed by less than 0.000001 across arm means and effects. The optional `--time-features curves` also ran with the packaged tagger.

With one CPU thread under concurrent load these examples took 48 to 59 seconds each and used about 1.2 GiB of resident memory per process. Larger studies, longer notes and different library versions can have very different costs. The measurements here describe a software test on 85 fictional records.
