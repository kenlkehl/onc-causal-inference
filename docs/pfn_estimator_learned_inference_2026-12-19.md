# Applying the learned reader to a new study

A single local bundle combines a neural sequence model, a table of **aggregate** background language statistics, a learned predictor of how informative each measurement is likely to be, a projection into shared directions and the [study-level model](pfn_estimator_training_2026-12-18.md). No patient records, clinical trait definitions, concept tags or prompts are required for deployment. This is research software. The synthetic evaluations do not establish suitability for treatment decisions.

Each patient supplies a list of dictionaries with `text` and a nonpositive `day_from_index`. Only factual pre-index observations belong here. A missing history can be `None` or an empty list. A patient may also have structured data and temporal streams. The encoder sees none of the observed outcomes, treatment assignments or study metadata. The study-level model receives these patient representations and the observed treatments and outcomes from the context.

### Preparing a reader

The separate [reader module](../oci/note_learning/inference.py) can prepare the context before outcomes are available. Use `device="cuda"` to accelerate the reader if a suitable GPU is available. The statistical regression uses the CPU. Avoid using many BLAS threads in small studies.

~~~python
from oci.note_learning.inference import load

model = load("research_models/learned_history", device="cpu")
fitted, c = model.reader.fit(context_notes)
q = fitted.read(query_notes)
print(fitted.diagnostics())
result = model.predict(endpoint="binary", treatment=a, y=observed, x=c, query_x=q)
~~~

For a single study the complete interface is simpler.

~~~python
result = model.predict(
    treatment=a,
    y=observed,
    endpoint="binary",
    notes=context_notes,
    query_notes=query_notes,
    diagnostics=True,
)
~~~

For continuous outcomes change the endpoint to `continuous`. For survival set `endpoint="rmst"`, use the observed times for `y`, set `event` to an array with one for observed failures and zero for censoring, and supply the chosen `horizon` in the same time units. The two arm estimates are restricted mean times at that horizon. For every endpoint `cate` is `mu1 - mu0`, and `ate` is the mean of those differences on the supplied query patients. The desired sign depends on the outcome.

The local vocabulary is learned from nonempty context histories. If more than 4,096 are present, the default takes a reproducible sample of 4,096 for the vocabulary and its coordinate system. All patients still enter the downstream study. Set `max_adaptation` when loading to change that memory and compute tradeoff. Changes to context order can affect the chosen sample and learned axes. More than one process calling the reader in parallel can use substantial memory. Keep the fitted map private to that context.

If a study has too few histories, constant text measurements or no positive local utility, the reader uses just the shared coordinates and records the reason in diagnostics. Missing histories produce missing coordinates. A study with no pretreatment text should use the tabular interface directly.

## Precision and repeatability

The initial development caches used BF16 in the neural sequence reader on CUDA. A numerical check found a maximum difference of .166 in the shared coordinates of two breast cancer query patients when scoring them in another batch. That is a computational effect even when the reader learns nothing from the other patients. It is large enough to avoid at prediction time. The [portable implementation](../oci/note_learning/inference.py) uses FP32 for the reader. The underlying trained weights are unchanged.

On the 4,608 development histories, the root mean squared difference between BF16 and FP32 shared features was .0667 with correlation .9977. In FP32, two implementations of the shared readout differed by at most .000038. Local coordinates matched exactly. The largest difference across 512 reordered queries was .000032, and across 20 individually scored queries .000025. These are engineering checks on that machine, with no promise of identical numbers on different accelerators. Clinical performance reported for those BF16 development caches should be distinguished from a direct evaluation of the portable implementation.

## Reproducing the precision check

After [learning the correlated directions](pfn_estimator_correlated_2026-12-19.md), use fresh output directories.

~~~bash
python -m scripts.estimator_lab.history_bundle lab/portable/tight --basis lab/neural/dirTight/basis.npz
python -m scripts.estimator_lab.history_parity lab/portable/tight lab/neural/dirTight/values
~~~

These commands exercise the pilot reader on the breast development population. Export needs the research artifacts. Once exported, the bundle itself suffices for prediction.
