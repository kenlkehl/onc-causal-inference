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
for kind in value blank; do
    dest=lab/reader_work/"quantity_$kind"
    python -m scripts.estimator_lab.quantity_fit "$cache" "$dest" "$kind" --bf16
    python -m scripts.estimator_lab.quantity_read "$cache" "$dest" {0..5}
done
~~~

Use the [treatment scoring driver](../scripts/estimator_lab/reader_panel.py) with the two sets of outputs and the same vocabulary measurements in both comparisons. Save the original reader as a third comparison. All of these analyses use development patients. The separate [additional-patient experiment](pfn_reserved_histories_2026-12-19.md) requires a fixed plan before any outcome generation.

The [encoder tests](../tests/test_quantity_reader.py) check agreement of the masked outputs when values change, sensitivity of the explicit version, isolation of different patients and handling of histories that contain no recognized measurement.
