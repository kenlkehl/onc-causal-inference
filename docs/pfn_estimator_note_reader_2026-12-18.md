# How a model can learn unnamed clinical measurements from notes

The input for this experiment is a list of pretreatment dates and note bodies. A patient can also have structured measurements, in which case they enter alongside the learned features. The reader never gets a list of clinical variables to find. It gets no indication that, for example, a triage call is important.

## Three kinds of learning

**Learn from other patients.** A neural network reads aggregated word patterns, numbers and timing. Its 128 outputs are learned by reconstructing numeric observations and language across different subsets of a patient's history. For example, the training corpus defines which expressions near numbers recur frequently enough to track. Nothing supplies a dictionary of laboratory names, diagnoses, treatment mechanisms or documented values. A rotation learned from how the neural outputs vary with recurring text can concentrate information about a characteristic into a small number of coordinates. The encoder and rotation are fitted on 84,945 synthetic records in a separate set of cancer families.

**Learn from the current study's language.** Terms that distinguish this study from background documentation can define new measurements. A recurring group of words and an opposing, almost mutually exclusive group can define two states of a single feature. The reader also keeps informative terms with evidence of just one state. It learns up to 24 coordinates on the context records. A separate variant uses a frozen sentence encoder and a generic English affirmation classifier, described in the [wording experiment](pfn_estimator_language_2026-12-18.md).

**Learn what kinds of documents recur.** The reader compares individual notes using a compressed representation of their words, phrases and openings. Spherical clustering of context notes discovers up to twelve groups. It summarizes counts, two measures of recent activity, and time since the last mention for each group and the history as a whole. The decay rates depend on the study's median note age. There is no billing code, supplied document type, or predefined time window for a particular finding. The fixed choice to examine counts and timing is a prior about what kinds of information may matter.

These three sources together give up to 204 columns. They all enter the same study estimator. A group of phrases might measure disease status, writing style, the specialty that authored a note, or a mixture of these. Its name and causal role are unknown. Treatment and outcome data enter the subsequent [response model](pfn_estimator_training_2026-12-18.md). New patients only apply the frozen representation fitted to their study.

## How much information survives?

Six development cohorts come from cancer families held out of feature training. Remove the generated findings summary from every note. For diagnosis only, fit a linear ridge model to recover each recorded measurement from the learned features of 4,096 patients. Score 512 different patients per cohort. The probe uses named measurements as **evaluation labels**. Neither its coefficients nor its outputs enter treatment prediction.

| Input to the diagnostic | Time since triage call | Recent call count | Recent note count | ECOG | Weight change | Cancer-specific findings |
|---|---:|---:|---:|---:|---:|---:|
| Neural features | 0.17 | 0.48 | 0.76 | 0.78 | 0.77 | 0.01 |
| Neural and local word contrasts | 0.17 | 0.47 | 0.76 | 0.78 | 0.77 | 0.89 |
| Neural and learned document timing | 0.95 | 0.88 | 0.93 | 0.78 | 0.80 | −0.01 |
| All three | **0.95** | **0.88** | **0.93** | **0.78** | **0.80** | **0.89** |

Entries are mean out-of-patient $R^2$ for the listed measurements. Cancer-specific findings average 48 binary indicators across six cancers. For each of 70 generic recorded fields, average over cohorts in which the field could be evaluated. The median across those 70 fields was 0.68 from the neural encoder and 0.79 with all three sources. The averages hide large variation. With all three sources, $R^2$ was about 0.06 for falls and 0.07 for incontinence. Several measures based on patient questionnaires had zero or negative scores. A direct stream of patient-reported outcomes may add information absent from the notes.

The source is synthetic. The [writing instructions](../synthetic_data/rich_records/prompts.py) require some phrases to appear word for word. Removing the summary still leaves much exact wording and repeated numeric information. Under paraphrasing and a change in the wording used for new patients, a simple word contrast can lose almost all its value. These numbers measure **information available to a supervised probe**. They do not measure accuracy of a clinical extractor, the reliability of an estimated patient benefit, or how much an unlabeled algorithm can infer about a real patient.

## Reproduction

Follow the [auxiliary split and corpus instructions](pfn_estimator_feature_learning_2026-12-18.md) to build the frozen vocabulary and clinical input arrays. The setup below includes the smaller comparison encoders used by the diagnostic. Use a fresh output location for each run. No download of a language model is needed for the main reader.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.cross_stream lab/history/denoise64 --dim 64 --hidden 192 --epochs 20 --text .3 --numeric 1 --dropout .20
python -m scripts.estimator_lab.cross_stream lab/history/plain96 --dim 96 --hidden 192 --epochs 20 --text 1 --numeric .25 --dropout .18
python -m scripts.estimator_lab.cross_stream lab/history/balance96 --dim 96 --hidden 256 --epochs 24 --text .8 --numeric 1 --dropout .14
python -m scripts.estimator_lab.cross_stream lab/history/scale80 --dim 80 --hidden 256 --epochs 32 --text .94 --numeric 1 --dropout .08
python -m scripts.estimator_lab.cross_stream lab/history/scale128 --dim 128 --hidden 384 --epochs 32 --text 1 --numeric 1 --dropout .12
python -m scripts.estimator_lab.directions denoise64 plain96 --metrics logcosh
python -m scripts.estimator_lab.directions balance96 --metrics logcosh
python -m scripts.estimator_lab.directions scale128 scale80 --metrics logcosh
python -m scripts.estimator_lab.dictionary fused=denoise64+plain96 --options logcosh
python -m scripts.estimator_lab.discovery_inputs -1
python -m scripts.estimator_lab.clean_inputs 0 1 2 3 4 5
python -m scripts.estimator_lab.clean_panel lab/clean_full.csv
~~~

The application can use a saved reader without those training inputs. The same chart was checked as a single new patient and in a batch of 512 across the full reader. Its 204 columns agreed exactly in that CPU test. The separate language model operates on batches and can exhibit small numerical differences. No outcome is needed for that check.
