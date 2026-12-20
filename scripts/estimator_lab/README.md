# Predict two potential outcome means from an observed study

This is a research model on the estimator lab branch. It takes a cohort with treatments and observed outcomes and predicts for new patients in the same study. It can use just dated notes. Adding structured variables and repeated vector measurements is optional. It needs no clinical concept list or disease-specific prompt.

The model has a learned text encoder, a study-specific vocabulary, statistical outcome and treatment regressions, interaction searches, and a neural network that learns to combine the estimates across studies. Regression and feature discovery run when a study is supplied. That step can take appreciable CPU time. No gradient update, cloud service or external language model is required for ordinary prediction.

For the learned reader studied on additional cohorts, start with [the larger text bundle](../../research_models/learned_history_large/README.md). It can be combined with structured baseline fields and dated measurements. The table gives the local choices for reading a chart.

| Data available | Model or option |
|---|---|
| Pretreatment notes | `research_models/learned_history_large` for 80 shared and up to 64 local features. The [compact reader](../../research_models/learned_history/README.md) uses 64 shared features. |
| Numbers within the notes | Add the [trained PFN number reader](../../research_models/learned_numbers/README.md) with its matched local TinyOncBERT. |
| Named observations at multiple times | Attach the [dated series reader](../../research_models/learned_series/README.md) when the channel identifiers and units agree. |
| Manually exploring alternate measurement methods | `research_models/study_effects` supports the experimental text switches below. |

The [standard portable archive](../../docs/pfn_estimator_portable_2026-12-19.md) and [archive with number attention](../../docs/pfn_numeric_archive_2026-12-20.md) run independently of the historical training data. All evidence is from synthetic studies. These estimators are for research.

## Run a complete example

Use the repository environment from the checkout root. Python 3.12 or 3.13 and the dependencies in [pyproject.toml](../../pyproject.toml) are required. The optional plots use matplotlib. The command below creates a new directory, with input files for 4,096 fictional study patients and 16 new patients. Use a fresh directory to repeat it.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
model=research_models/learned_history_large
run=artifacts/text_study_example

python -m scripts.estimator_lab.example "$run"
python -m scripts.estimator_lab.predict "$model" \
  "$run/context.jsonl" "$run/query.jsonl" "$run/predictions.json" \
  --endpoint binary
python -m scripts.estimator_lab.example "$run" --check "$run/predictions.json"
~~~

The example deliberately repeats simple phrases. Three findings together influence the benefit. Another variable influences both treatment choice and prognosis. The last command reads the known answer for the demonstration after prediction. The predictor has access only to the two input files and the fitted model. Example results illustrate the interface. With the large learned reader on the example seed, all 16 predicted signs were correct. The mean prediction was +0.4 percentage points against +4.0 true, and the estimated difference between the two benefit groups was 14.4 points against 26.0 true. This is a useful illustration of shrinkage in this deliberately repetitive example. See the [cohort transfer study](../../docs/pfn_cohort_transfer_results_2026-12-19.md) for the broader comparison.

## Prepare a study

Use JSON Lines with a different string identifier on each row. An identifier cannot occur in both files. The order of query patients is preserved in the output. Each person supplies only the information available at a common treatment decision. For a note on the decision date, check that the text was available **before** treatment. The software rejects positive offsets and cannot detect future facts recorded at an earlier date.

A short example of one row from an observational study follows.

~~~json
{"id":"A14","treatment":1,"y":0,"x":[62,null,1],"notes":[{"day_from_index":-12,"text":"The focus is round. The measured size is stable."}]}
~~~

A new patient supplies measurements without an outcome or treatment.

~~~json
{"id":"B22","x":[58,4.1,0],"notes":[{"day_from_index":-6,"text":"Scan shows a narrow signal. Focus is oval."}]}
~~~

Supply at least one of the following on **every** row in both files.

* `notes` contains an array of objects, each with `day_from_index` and `text`. A negative day denotes how far before the decision the document was available. Use `null` or an empty array for a missing history. The reader learns generic patterns from earlier histories and discovers additional vocabulary and documentation types in this study. It needs nonempty context histories to fit. No LLM request leaves the machine.
* `x` contains numeric table values in the same positions, scales and coding for every patient. Use `null` for missing values. Omit the field entirely for a text-only study. When the last D columns represent one dense embedding, supply `--embedded D` to try separating hidden directions and to enable additional projections. This option uses the supplied embedding dimensions. Text learned by the internal reader is handled separately.
* A full-rank block of hundreds of embedding columns can cost substantial time and memory. To try reducing that block, add `--embedding-rank auto` or a positive integer. This retains a subspace fitted to the context vectors. It assumes clinically important information is concentrated in high-variance directions. The optional output reports the original and retained widths and fraction of variance retained. Review the [wide representation experiment](../../docs/pfn_estimator_dense500_2026-12-19.md) for limitations and examples.
* `series` is a mapping of stable measurement keys to lists of [day, value] pairs, for example `{"m7":[[-18,5.2],[-3,4.8]],"m12":[[-11,13.5]]}`. Each measurement can occur on different dates. The [reader](../../docs/pfn_estimator_irregular_2026-12-19.md) learns patterns of change from the context patients. Keep units consistent within a key. The names carry no medical interpretation. Use `null` or an empty mapping for a missing record.
* `streams` contains a single record, for example `{"days":[-18,-3],"values":[[0.6,-0.2],[0.4,0.1]]}`. Each vector must have the same width and meaning across patients and visits. Use `null` for a missing stream. The model needs multiple context patients with repeated observations. It fits a common transformation on context only. Choose from `--summaries last mean change` for this input. The default is the last observation. Change needs at least two distinct dates. See [the timing experiment](../../docs/pfn_estimator_temporal_2026-12-18.md) for assumptions.

Supply treatment as the number 0 or 1 for each context patient. A minimum of five patients per arm is a software condition. Useful precision can require thousands, and larger samples cannot compensate for absent overlap or omitted clinical information.

| Endpoint | Context responses | Meaning of the two estimates |
|---|---|---|
| `--endpoint binary` | `y` is 0 or 1 | Probability of the event |
| `--endpoint continuous` | `y` is a finite number | Expected value in its original units |
| `--endpoint rmst --horizon 730` | `y` is observed follow-up, `event` is 1 for the event and 0 for censoring | Expected time free of the event up to 730 time units |

The survival horizon must be positive and in the same time units as follow-up. The estimator truncates later follow-up at the horizon. It can decline to report results when the horizon lacks support. Its censoring correction uses working models and regularized inverse weights. The resulting prediction is a restricted mean. It cannot be read as a hazard ratio or a survival curve.

## Interpret the file

Each patient receives `mu0`, `mu1` and `cate = mu1 - mu0`. The separate `ate` is the mean difference for the **query patients**. A positive number always means a higher expected outcome on treatment 1. Whether that is beneficial depends on the outcome. A binary estimate of 0.04 is four percentage points. The file contains point predictions. It has no uncertainty guarantee for an individual patient.

The output includes arm sizes and counts of learned features and missing histories. It is created with private permissions and will not replace an existing file. Both inputs and outputs can be sensitive. Keep them in an appropriate local research environment. Use trusted weights. The loader checks component digests against the local manifest, which provides a consistency check for the files.

### Reordering the same data

Some fits split patients into folds and search over subsets of measurements. Changing the file order can change an estimate. To make repeated analyses comparable, use the same complete context and stable arbitrary identifiers. Add `--order-repeats 4` for a more expensive check, or call `model.predict(..., context_ids=ids, order_repeats=4, diagnostics=True)`. This sorts the context by a digest of the identifier before feature learning. The identifier is excluded from predictors. The procedure then sorts columns by their context values within each modality, makes four independent shuffles of rows and columns using fixed seeds and averages both arm predictions. It leaves the query order unchanged. If two columns agree for all context patients but disagree in a query patient, their tie can still matter. The diagnostics include the number of ties and the RMS and maximum standard deviations of patient effects over these orders. These describe algorithmic variability. Sampling error and uncertainty about confounding require separate analyses.

With order averaging, each patient record also includes the sample standard deviations of the two arm predictions and their difference (`order_mu0_sd`, `order_mu1_sd`, `order_cate_sd`). The smallest and largest treatment contrasts across the same fits appear in `order_cate_min` and `order_cate_max`. If these span zero, the sign may depend on the arbitrary order of identical evidence. These ranges describe only the fitted shuffles. They have no confidence level. The clinical meaning of a positive change depends on which event or outcome is being modeled.

For any fixed patient and target, the average of the squared errors over shuffles equals the squared error of the averaged prediction plus the variance across shuffles (using the number of shuffles as denominator). This identity holds for each arm, the difference and its study average. Averaging can remove some variability across orders even when every shuffle shares the same bias. The default uses a single fit in the supplied order.

### Optional text readers

The following options are specific to the `research_models/study_effects` bundle. To try them, pass that directory as the first argument to `scripts.estimator_lab.predict`. The learned history bundles have their own built-in word and date models.

* With a local sentence model, add `--group-phrases` for alternative ways of saying the same thing. The model learns which phrases may indicate different states of one measurement from context co-occurrence. See the [wording study](../../docs/pfn_estimator_synonyms_2026-12-18.md).
* `--learn-numbers` or `model.with_quantities()` looks for recurring levels, changes and curvature of quantitative observations over time. The measurements it adds appear in the `numeric_columns` count. It needs at least 48 nonempty context histories. It learns from the notes without a list of variable names. Different units, ambiguous dates, altered names and mixed measurements can defeat it. See the [serial assay test](../../docs/pfn_estimator_quantities_2026-12-19.md).
* `--local-vocabulary` or `model.with_local_vocabulary()` adds up to 64 features for distinctive words or phrases in the current study. It uses only the language in the context, the other text features and the reference word frequencies. The option activates with at least 128 nonempty histories. See the [sentence removal experiment](../../docs/pfn_estimator_local_terms_2026-12-19.md).
* Add `--word-factors` or use `model.with_word_factors()` to also search for groups of individually unreliable clues. This learns up to 32 additional measurements from patterns of words occurring together or excluding one another. The number learned appears as `factor_columns`. It needs at least 16 nonempty context histories. The [mixed history experiment](../../docs/pfn_estimator_mixed_words_2026-12-19.md) compares the default context-based factors with common-word and reference-weighted variants. It adds no columns if there is insufficient variation. A word group can reflect documentation practices or patient traits. The ordinary prediction API uses the same outcome estimator with these added inputs. The [experimental correction for clinician information](../../docs/pfn_estimator_unspoken_2026-12-19.md) is a separate research method.
* Use `--report-factors` or `model.with_report_factors()` to learn from recurring descriptions of indirect observations. The reader looks for alternative statements and learns which observations travel together across people. Optionally use `--report-encoder PATH` or `model.with_report_factors(directory=path)` with a local sentence encoder for unfamiliar wording. This can be expensive on long histories. See the [prose and author-style test](../../docs/pfn_estimator_reports_2026-12-19.md). Choose one of `--report-factors` and `--word-factors`. Both retain the neural, lexical and timing inputs.
* If the same core observations recur inside longer statements, combine `--report-factors --report-fragments` or use `model.with_report_factors(fragments=True)`. This searches for [recurring phrases without a specified vocabulary](../../docs/pfn_estimator_fragments_2026-12-19.md). Removing surrounding text can lose qualifiers, including negation. Fragment discovery is experimental and can be expensive on large collections.
* For a longer chart, try `--report-factors --report-encoder PATH --report-context` or `model.with_report_factors(directory=path, document_context=True)`. This learns from whole recurring statements. It uses nearby statements in the same note to help interpret previously unseen language. This option uses exact measurements for the study patients, so language transfer can cause a systematic difference for the new patients. It is separate from fragment discovery. Neither option can establish that a phrase describes the patient, the time of onset, or a causal risk factor.

The optional sentence reader uses a locally installed [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) directory via `--language-model PATH`. It replaces study-specific word contrasts with semantic neighborhoods. It retains the numerical, neural and timing inputs. Use `--device cuda` for CUDA inference if available. The model loads locally with downloads and remote code disabled. The default path runs on CPU.

Add `--group-phrases` to the sentence option to learn [groups of alternative descriptions](../../docs/pfn_estimator_synonyms_2026-12-18.md) in the context cohort. Use a local Qwen3 embedding model. In Python use `model.with_language_model(path, grouped=True)`. The procedure has no list of findings to recover.

## Use Python

~~~python
from oci.note_learning.inference import load

model = load("research_models/learned_history_large")
result = model.predict(
    treatment=assignment, y=observed_response, endpoint="binary",
    notes=context_histories, query_notes=new_histories,
    diagnostics=True,
)
~~~

Each history is a list of dated note dictionaries. Numeric and repeated inputs use `x` and `query_x`, or `streams` and `query_streams`. For survival also pass `event` and `horizon`. The caller is responsible for patient identity and for separating the context and query in this lower-level interface. Score a batch of new patients in a single call to share the context fit.

### Using a pretrained reader for dated measurements

For the 90 measurement channels in the [learned time-series model](../../research_models/learned_series/README.md), add `--series-model research_models/learned_series`. This option uses the original dates and units, keeps the reader weights fixed and reports how many observations could be used. It also works jointly with `research_models/learned_history` for clinical notes.

## What permits a causal interpretation?

The treatment versions, decision time, outcome and follow-up definition must be coherent. Comparing the two estimates causally requires exchangeability after measuring baseline characteristics, treatment support and consistency, with additional follow-up assumptions for survival. These conditions can fail even if a predictor fits the observed outcomes extremely well. The [measurement example](../../docs/pfn_estimator_measurement_2026-12-18.md) illustrates this with exact probabilities.

The model was developed with synthetic histories and observational simulations. It is experimental and has no clinical validation. For the training design see [factual-response learning](../../docs/pfn_estimator_training_2026-12-18.md) and [learning from notes](../../docs/pfn_estimator_note_reader_2026-12-18.md).

## Check a separate randomized sample

When an independent trial is available, [validate the predictions with one observed outcome per participant](../../docs/pfn_estimator_randomized_2026-12-18.md). The check estimates the benefit of personalization over a constant effect, two arm calibration curves, and the error of the average effect. It requires known randomization probabilities under independent assignment. Point estimates require complete ascertainment. For a trial with censored survival outcomes, use `--censoring-bounds` to [bound all these results while retaining every participant](../../docs/pfn_estimator_followup_2026-12-19.md).

When treatment choice may depend on information absent from the predictions, a separate [sensitivity analysis](../../docs/pfn_estimator_sensitivity_2026-12-18.md) can bound the same scores under explicit assumptions. The nominal treatment probabilities must be fixed independently. The procedure cannot verify the assumptions.
