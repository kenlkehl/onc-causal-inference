# Learning a study vocabulary from whole histories

The [direct text experiment](pfn_estimator_neural_reader_2026-12-19.md) has two potential weaknesses. Short random passages often omit the sentence that matters, and the subword vocabulary is learned on other kinds of cancer. Here we test whether a network trained on the current study's complete histories can recover the missing information.

All fitting in this experiment uses only text for the 4,096 context patients. Each of the 512 new patients is transformed independently afterward. The context-only vocabulary, standardization, projection and denoiser receive no diagnoses, named features, assignments, responses or simulator parameters. There are no clinical language rules. The same experimental removal of the synthetic summary applies to all readers, and there is a separate comparison after removing the explicitly required wording.

## Unsupervised representations

Start with sequences of byte-pair tokens from the vocabulary learned on the auxiliary histories. Count how often each token occurs in the entire patient record. Use log(1 + count), center in the context and rescale each column to have similar variance, with a floor of .1 added in quadrature. Exclude context constants.

For the [denoising objective](../oci/note_learning/cohort.py) hide a random half of the token coordinates, taking all occurrences of a chosen token out of the input. Learn a 128-dimensional representation to estimate the missing standardized counts by squared-error loss. A linear input projection and a nonlinear residual network precede a linear decoder. Each update sees a different mask. There are 700 updates of 128 patients on each context. A linear comparator uses the first 128 principal components of exactly the same inputs.

Two changes to this objective have separate controls.

* **Study vocabulary.** Learn up to 8,192 additional token merges on a random 8,192 complete documents from the context, using another [byte-pair tokenizer](../oci/note_learning/segments.py) with one symbol per input token. Contiguous learned units can span word and punctuation boundaries and must stay within a document. The inputs can include sequences uncommon in the auxiliary populations. Use the same learned vocabulary to encode the new patients.
* **Variance relative to other studies.** Use the diagonal of the covariance in a background population as the denominator in scaling the context inputs. The background consists of up to 512 patients from each of the same four auxiliary cohorts used by the transformer pilot. Hold the vocabulary fixed in both populations. This raises the relative importance of variation that is unusual in other studies.

Writing $S$ for the context covariance before scaling and $B$ for the diagonal background variance plus $.1^2 I$, the second linear comparator solves the successive maximizations of

$$
\frac{v^\top S v}{v^\top B v}.
$$

Indeed the principal directions of $B^{-1/2} S B^{-1/2}$ give these solutions after multiplying by $B^{-1/2}$. It is a *statistical* assumption that between-record variation novel to a site may represent local clinical characteristics. A different writer, template, documentation workflow or case mix could produce the same effect.

The comparison ignores word order within the history beyond learned contiguous units. It also ignores dates. It serves as an unsupervised alternative for learning new patterns, with no guarantee of capturing trends, causal adjustment or benefits. The [factual-response reader](pfn_estimator_trial_reader_2026-12-19.md) uses a different training signal.

## Initial results

Two development populations, breast and liver cancer, informed the design. Here the same text has been supplied for all learning methods. The named clinical findings enter only the separate supervised probes. The final three columns are the estimated percentage gain from a [hypothetical population linear contrast](pfn_estimator_information_2026-12-19.md), computed after feature learning. They measure information in the vectors, not gains achieved by treatment prediction.

| Inputs | Reduction | Disease findings R² | Shared fields R² | Binary | Continuous | RMST |
|---|---|---:|---:|---:|---:|---:|
| Auxiliary vocabulary | Denoising network | .068 | .375 | 11.4 | 12.1 | 11.0 |
| Auxiliary vocabulary | Principal components | .123 | .439 | 14.8 | 16.1 | 14.4 |
| Auxiliary vocabulary and background variance | Denoising network | .149 | .360 | 12.8 | 13.5 | 12.5 |
| Auxiliary vocabulary and background variance | Principal components | .261 | .399 | 17.4 | 17.9 | 16.3 |
| Study vocabulary | Denoising network | .055 | .401 | 6.4 | 8.6 | 8.1 |
| Study vocabulary | Principal components | .113 | .480 | 13.8 | 15.7 | 14.2 |
| Study vocabulary and background variance | Denoising network | .264 | .381 | 15.2 | 17.4 | 15.9 |
| Study vocabulary and background variance | Principal components | .613 | .372 | 26.2 | 29.0 | 27.2 |
| [Existing reader](pfn_estimator_note_reader_2026-12-18.md) | Neural, vocabulary and timing | .781 | .642 | 34.0 | 37.5 | 37.7 |

The linear methods did better than their neural counterparts in this pilot. Giving the model new units of language on its own offered little improvement. Knowing which directions varied much more in this study made a large difference in the presence of repeated, prescribed wording. The background adjustment helped the disease findings more than generic measurements. The existing reader uses 204 coordinates and has access to timing. Its comparison includes the difference in dimensionality and inputs.

### What remains after prescribed statements are removed?

Repeating the strongest study vocabulary and background adjustment after removal gives 13.2%, 14.5% and 13.6% for the population linear readout with binary, continuous and restricted mean outcomes. The corresponding estimates with the denoising model are 9.3%, 10.6% and 9.7%. The supervised diagnostic on disease-specific findings drops from .613 to .208 with the linear method, versus .781 to .088 with the existing reader. On the other hand, the original representation retained much more about shared fields, with .642 versus .361. These differences motivate [combining the new and transferred representations](pfn_estimator_joint_reader_2026-12-19.md). Neither comparison by itself demonstrates better causal estimation.

## Reproduction

Run [preprocessing](pfn_estimator_neural_reader_2026-12-19.md) on the same separate populations first. This example uses the first two development cohorts. Select a new output name when changing the indices or the input condition.

~~~bash
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for model in local background extended combined; do
    flags=()
    if [[ $model == background || $model == combined ]]; then flags+=(--background); fi
    if [[ $model == extended || $model == combined ]]; then flags+=(--segments); fi
    python -m scripts.estimator_lab.cohort_patterns "lab/neural/$model/values" 0 1 \
        --groups develop "${flags[@]}"
    python -m scripts.estimator_lab.neural_information "lab/neural/${model}_early" 0 1 \
        --groups develop --models "$model" --views learned_denoised learned_components
done
~~~
