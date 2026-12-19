# Offline study prediction with a learned chart reader

This research model estimates an outcome mean under each of two treatments for each query patient. It can learn from dated notes, structured measurements or both. The same regression also accepts a vector time series and an optional reader for named numeric measurements.

All training and testing to date use synthetic data. The predictions are for methods research. They do not establish the safety or efficacy of a treatment. Causal interpretation requires a well-defined intervention, appropriate measurement of confounders and treatment support. Survival analysis also needs adequate follow-up and assumptions about censoring.

## Running on a separate machine

To build the archive from the research branch run `python -m scripts.estimator_lab.portable study.zip` at the repository root. Extract it and enter the `learned_study` directory. The files include the two learned readers, the study predictor and their dependencies within this project. There is no simulator, historical patient dataset, causal program or clinical phrase dictionary in the archive. The model weights, tokenizer and aggregate vocabulary statistics embody the history of synthetic training.

Use a trusted copy of the package and the repository Python environment. A CPU suffices. The test environment used Python 3.13, NumPy 2.3.5, SciPy 1.15.3, scikit-learn 1.6.1, PyTorch 2.13.0, tokenizers 0.23.2 and Numba 0.65.0. No external inference service or model download is needed. The first call can take longer while Numba compiles code.

~~~bash
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I run.py context.jsonl query.jsonl predictions.json --endpoint binary
~~~

`-I` ignores Python path settings and the user's site packages. The entry point loads the included local code. The digest list checks the files against the export. Keep all inputs and outputs in an environment suitable for the data. The program creates a new output file and rejects existing filenames.

## Data for one study

Each file has one JSON object per line. Use a different string ID for each patient. Put only information available before the treatment decision into the patient measurements. Use the same fields and units throughout a study.

One context line for a binary study might read

~~~json
{"id":"c173","notes":[{"text":"Back at work part time.","day_from_index":-6}],"treatment":1,"y":0}
~~~

One query line might read

~~~json
{"id":"q2","notes":[{"text":"Has returned to work full time.","day_from_index":-14}]}
~~~

Supply one of the following endpoint definitions. Every context patient has an actual treatment of 0 or 1 and a recorded outcome. Include both arms with at least five patients each. The software minimum provides no assurance that the study can detect differences in benefit.

| Option | Context observations | Predicted mean |
|---|---|---|
| `--endpoint binary` | `y` equal to 0 or 1 | Probability of the event |
| `--endpoint continuous` | Numeric `y` | Expected value |
| `--endpoint rmst --horizon 730` | Time `y` and `event` equal to 1 for a failure or 0 for censoring | Mean survival restricted to 730 time units. Use the same units for times and horizon |

At least one measurement field is required. The following options can be combined.

* `notes` holds a list of dated notes. A day of zero means the observation preceded the decision on that day. Use `null` for a missing history.
* `x` holds numeric table entries with the same meaning at each position. Use `null` for missing entries. To identify a final block of 64 dense coordinates in this table, add `--embedded 64`.
* `streams` holds an object like `{"days":[-31,-8],"values":[[1.4,0.5],[0.5,0.2]]}`. Values have consistent width. By default the representation uses the last measurement. Optional `--summaries last mean change` adds two summaries.
* `series` holds a mapping such as `{"lab|albumin|g/dL":[[-32,3.9],[-5,3.6]]}`. Add `--series` to use the learned reader. Match names, units and coding to `learned_series/model.json`. Code and visit indicators use value 1. Unknown keys are ignored by that reader. Check the diagnostics. Without the flag a separate reader fits summaries within the study.

For each query person the output includes `mu0`, `mu1` and `cate` equal to `mu1 - mu0`. The reported `ate` averages these differences over the supplied query population. A positive difference means a higher expected value on treatment 1. Whether that is desirable depends on the endpoint. Treatment effects are conditional means, and a patient will realize just one outcome. An optional `--order-repeats 4` averages fits under different row orders and quantifies algorithmic instability. That variation is not a confidence interval.
