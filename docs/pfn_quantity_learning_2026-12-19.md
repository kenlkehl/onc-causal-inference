# When does knowing the exact number help a text reader?

December 19, 2026 · Methods for the synthetic history experiment

The history “hemoglobin 8.4 g/dL” contains two clues. The words suggest what was measured. The number describes the patient. We want to learn both without maintaining a glossary of measurements, clinical cutoffs or diagnosis rules.

The [PFN study](pfn_representation_study_2026-12-19.md) directly tests the older reader's numeric and temporal components. Here we also try its idea of representing a number separately from its meaning in the newer neural reader. This allows all 84,945 historical patients to contribute to training and validation with relatively little storage.

## Two matched versions

Both versions start with the same complete history, processed by the same [frozen neural reader](pfn_estimator_parallel_2026-12-19.md). Both have a second trained network that sees a short passage around each number and the date of the note.

* **Explicit quantity** gives the second network the value as well.
* **Context only** gives this network a zero at every numerical position.

The original reader still sees the digits in both conditions. The comparison measures the extra value of providing the magnitude explicitly. It cannot establish that words alone predict outcomes. An additional comparison against the original reader checks whether the extra network itself helps.

### Separating words from numbers

Use the [original detector](../oci/models/htr_number_summary.py) on each cleaned note. It reads unsigned decimal numbers, allows grouped thousands and uses basic spelling constraints to avoid some identifiers. Signs, dates, reference intervals and complex units can be ambiguous. The detector can miss measurements or capture numbers with no clinical meaning.

The [window extractor](../oci/representation_lab/windows.py) translates character positions to the byte offsets of the text tokenizer and checks that the lengths agree in each note. Each entire number becomes one marker, even if it previously occupied several tokens. We collapse the optional leading space with it. In a development test “10” and “200000” occupied different numbers of tokens and the space was sometimes separate. Leaving it intact shifted the surrounding words and leaked information on how the value was written. [Tests](../tests/test_numeric_windows.py) compare the resulting passages under changes of decimal formatting, check Unicode alignment and prevent the surrounding words from crossing note boundaries.

For each mention take the six vocabulary tokens on each side. Adjacent amounts are already hidden. All matches enter the reader, so the size of this input changes with the patient's history.

### Learning what to measure

The [encoder](../oci/representation_lab/quantity.py) learns 64 ways to weight these mentions. A learned function of the words determines the weight along with two recency terms. For each set of weights the model computes summaries of the dates, values and nearby language. These include the average and dispersion of log magnitude, smooth periodic functions of that magnitude, and its change with time. The change calculation uses a small denominator adjustment to stabilize short histories. A neural network then maps the summaries to 128 features per patient.

The word vectors start from the same model in both versions. The two networks learn on the same patients from the same randomized studies, with the same initialization, sequence of patient batches and optimization schedule. Historical treatment assignments and outcomes teach the reader through 96 shared directions estimated from 3,072 simulated trials. For each trial a patient contributes one factual outcome. The same simulated person appears in many trials, which gives unusually strong training supervision. Each batch compares patients within a cancer population. The checkpoint with the lowest validation error supplies the second reader.

A separate set of 1,536 randomized studies learns an 80-dimensional projection of the two readers together. The 64 vocabulary measurements learned in the new study are held fixed. Each version passes the same total width of 144 to the same treatment estimator. Both networks work on pretreatment text only. The model receives no name or role for the simulated effect modifiers, no query treatments or outcomes, and no counterfactual labels. A separate scoring calculation can use the true expected outcomes for synthetic patients.

### Reproduction

Start with the [indexed histories](pfn_estimator_sequence_2026-12-19.md), large text reader, canonical labels, historical note states and independent trial arrays prepared by the other experiments. Set `cache` to a fresh local directory. Sharding over the cohort indices is optional.

~~~bash
cache=lab/reader_work/quantity_v2
python -m scripts.estimator_lab.quantity_extract "$cache" --groups auxiliary develop extra
panel=lab/reader_work/fixed_text/parallel.npz
python -m scripts.estimator_lab.reader_archive lab/neural/parallel/best.pt "$panel"
for kind in value blank; do
    dest=lab/reader_work/"qty23_$kind"
    python -m scripts.estimator_lab.quantity_fit "$cache" "$dest" "$kind" --bf16
    python -m scripts.estimator_lab.quantity_read "$cache" "$dest" {0..5} --text-panel "$panel" --penalty .23
done
~~~

The initial layout with regularization 0.35 did not use all 80 columns in the context-only version. The matched comparison uses 0.23 for both, chosen to activate all 80 columns. Use a common [archive](../scripts/estimator_lab/reader_archive.py) of historical text vectors computed in deterministic FP32. The six development populations use their saved BF16 neural text features in both conditions. The additional-patient plan computes the neural text features in FP32. The projection and measurement encoder remain fixed.

Use the [treatment scoring driver](../scripts/estimator_lab/reader_panel.py) with the two sets of outputs and the same vocabulary measurements in both comparisons. Save the original reader as a third comparison. All of these analyses use development patients. The separate [additional-patient experiment](pfn_reserved_histories_2026-12-19.md) requires a fixed plan before any outcome generation.

The [encoder tests](../tests/test_quantity_reader.py) check agreement of the masked outputs when values change, sensitivity of the explicit version, isolation of different patients and handling of histories that contain no recognized measurement.

## Result at the same feature width

The extra values made some features easier to recover. A diagnostic regression in the study patients was given the identity of each clinical variable and asked to reconstruct it in new patients. We then applied the study's known interaction function. The mean R² for the lab interaction rose from .849 to .873 and for the timing interaction from .607 to .676. These are six-population averages. The diagnostic has far more supervision than a treatment study receives.

The treatment estimator received only feature vectors and the study's observed assignments and outcomes. Each row summarizes 30 synthetic studies using 4,096 context and 512 query patients per population. The main columns are RMSE. Binary and RMST errors are in percentage points of risk and of the follow-up horizon. Continuous errors use units of outcome noise. The last column measures errors in groups of predicted outcomes for each arm.

| Endpoint | Inputs | CATE | ATE | Arm error | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | Original reader | 7.00 | 2.00 | 10.22 | 2.30 / 2.15 |
| | Plus passages | 7.05 | 2.12 | 10.50 | 2.47 / 2.23 |
| | Plus passages and values | 7.02 | 2.07 | 10.59 | 2.59 / 2.30 |
| Continuous | Original reader | .228 | .063 | .464 | .082 / .079 |
| | Plus passages | .231 | .067 | .478 | .083 / .077 |
| | Plus passages and values | .231 | .067 | .459 | .085 / .076 |
| RMST | Original reader | 7.56 | 1.64 | 9.09 | 2.35 / 2.37 |
| | Plus passages | 7.78 | 1.68 | 9.38 | 2.43 / 2.30 |
| | Plus passages and values | 7.62 | 1.81 | 9.25 | 2.55 / 2.49 |

The value channel helped some outcomes compared with reading just the passage. Compared with the original reader, the variants raised CATE and ATE error at all three endpoints. The differences were small for some comparisons. Neither justifies replacement. A separate [PFN experiment](pfn_numeric_transfer_2026-12-19.md) tests a longer contextual reading of each measurement.
