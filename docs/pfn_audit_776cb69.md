# PFN audit through 776cb69

This review covers the five medium and six low findings in the December 16
audit of `ee75d7c` through `776cb69`. The numerical checks used synthetic
training studies, an RTX A6000 and PyTorch 2.13. The reuse analysis used
synthetic training features, cache metadata and fingerprints. No sealed
evaluations were opened.

**Training decision.** Continue the pinned round-one tabular run. The
numerical issue is reproducible on a constructed design. It did not occur
in a replay of 1,200 scheduled studies. The text feature and frozen-head
changes apply to the subsequent multimodal work. The checkpoint format
and the three targets remain unchanged.

## Ridge and timing

* **M1.** The mixed solver resolves borderline leverages first. For
  ill-conditioned designs it checks how flat the errors are over exactly
  the penalties used for blending. An excluded penalty can otherwise
  conceal a nearly flat curve. A regression test uses 2,500 rows, 120
  columns, one leverage outlier and a projection rounded to one. It
  compares the penalty weights with an FP64 reference to within 0.000001.
* **L1.** A nonfinite projection discards the entire calculation and
  retries in double. This prevents invalid gradients through a discarded
  infinity. A forced overflow test checks both values and derivatives.
* **L2.** Keep the pivot guard on the FP32 query solve for designs with
  at least as many columns as rows. A unit-scale Gaussian example triggers
  the guard. Actual gated designs often have smaller column norms. The
  separate dual residual calculation remains in double.
* **M2.** The timer stops collecting events at the end of the original
  forward pass. Gradient checkpoints can retain the timed callable until
  backward. With full recomputation the old timer counted extra events.
  Under default early stopping the small reproduction recorded no extra
  completed pairs. The corrected timer counted two slot operations and
  one sample operation for a two-layer context in both cases. Historical
  per-operation fractions need this caveat. Elapsed training time came
  from a separate clock.

With the corrected timer, at 4,000 patients and 500 columns the study
layers took 69.1–72.9% of the BF16 training forward pass and ridge took
19.9–23.6%. With FP32 evaluation the shares were 92.5–93.6% and
4.4–5.4%. These ranges span binary, continuous and RMST runs on one
A6000 using the step-4,000 weights, mixed ridge, one warmup and three
timed repetitions of context conditioning per setting. They do not
estimate a 20,000-patient G4 optimizer step.

For the replay, the weights stayed fixed at step 5,000. The episode seeds,
sizes and role hints followed the production schedule for steps 5,001–5,100.
Endpoint counts and mean study dimensions matched each logged update.
Of 3,946 tall fits, 610 had a flat error curve and none excluded a penalty
at the leverage cutoff. Residuals and leverages matched the audited
implementation on every tall fit. Of 1,149 wide or square fits, 15 needed
the full double fallback. Routing every wide case to double would bypass
1,134 successful FP32 query solves. This sample cannot rule out rare
failures under different weights or priors.

## Attention and numerical checks

**M3.** The parent multimodal model now specifies the phase for attention.
Freezing the head leaves gradients to the encoder intact. A CUDA probe
recorded BF16 on all 11 attention calls per training forward in the initial
freeze, joint training and notes-only freeze. Evaluation and inference mode
used FP32 throughout. See [precision settings](tabular_precision.md).

On 63 fixed synthetic studies, the following absolute changes in the
predicted treatment contrast came from changing only BF16 versus FP32
study attention with mixed ridge. These measure arithmetic sensitivity.
They cannot establish accuracy against patient outcomes.

| Endpoint and units | Mean absolute change | Maximum |
| --- | ---: | ---: |
| Binary risk difference, percentage points | 0.00935 | 0.1231 |
| Continuous, context outcome SD | 0.000598 | 0.00361 |
| RMST, fraction of the horizon | 0.000106 | 0.00131 |

The scheduled 64-study selection panel also ran at steps 4,000, 5,000 and
6,000 under all four combinations of ridge solver and attention precision.
At fixed weights the widest range of selection scores was 0.000054.
With mixed ridge and FP32 evaluation, the three scores were 0.71793,
0.75129 and 0.73680. Changing the arithmetic for evaluation accounts for
little of the difference between these checkpoints. This comparison
cannot isolate the effects of the training arithmetic on later weights.

The panel used the step-5,000 checkpoint, 500 features and 128 queries
per study. Each endpoint had three draws at each context size of 80, 200,
400, 800, 1,200, 2,000 and 4,000. A continuous study with an outcome SD
of 0.00775 around a baseline of −8.58 exposed extra rounding error. The
readout now computes moments on the centered histogram grid and adds
the arm baseline once. Applying that formula to both sets of logits reduced
the largest change attributable to the query implementation from 0.000492
to 0.0000215 context SD. Including the readout change itself, the maximum
before-to-after change was 0.000370 context SD.

**M4.** Large FP32 queries are split over independent rows. Each row
retains every context patient in its attention calculation. On backends
that allocate the full score matrix, context and query passes also limit
the number of patient pairs per block. The last
layer mixes all feature slots before computing cross-attention for the
outcome token alone. The combined query budget counts that token. Direct
tests compare values and gradients with full attention over every slot.

| Synthetic query rows | Context patients | Previous peak | Updated peak |
| ---: | ---: | ---: | ---: |
| 10,000 | 80 | 10,316 MiB | 3,335 MiB |
| 8,000 | 400 | 8,253 MiB | 3,331 MiB |

These are incremental query workspaces for eight layers, 65 slots and
width 320. The probe reuses a synthetic context tensor across layers and
excludes resident model and input storage. A row represents one arm or
the propensity calculation. These numbers cannot size a complete inference job.

In a separate single-layer check with the CUDA math kernel forced,
both inputs fit without tiling. Limiting the size of the score matrix
reduced peak additional memory from 4,870 to 826 MiB for 1,000 context
patients and from 4,015 to 816 MiB for 820 queries against that context.
The maximum absolute difference in layer output was below 0.000002.

## Resampling, provenance and data visibility

* **M5.** A TF-IDF term needs two distinct context patients. Bootstrap
  copies still carry their statistical weight. Empty vocabularies use zero
  columns in the live and cached paths. [Patient intervals](patient_intervals.md)
  describes the within-study bootstrap. [Stream C](design_notes/stream_c_documentation.md)
  describes the separate issue of chart reuse between training studies.
* **L3.** Precision forks compare the recorded schedule, accept the older
  library hash location and reject conflicting hashes or a best checkpoint
  from the future. A trial copy of the step-5,000 snapshot preserved all
  weights, AdamW states, metric rows and the step-4,000 best checkpoint.
* **L4.** A fresh Python multimodal run records its resolved prior and
  evaluation size even when an old prior record exists. When reusing
  a results directory, a fresh start saves previous checkpoints, metrics,
  training arguments and local bank snapshots together under `previous_runs/`.
  This avoids selecting a stale best checkpoint or combining monitor histories.
  A resume keeps the history and checks the prior and the library digest.
* **L5.** Legacy Stream B chooses notes-only visibility before simulating
  censoring. Hidden structured events cannot supply its utilization score.
  Multimodal prediction checks the endpoint before reading either cohort.
  Tabular cross-validation checks labels and follow-up before scoring
  any fold. IDs beginning with `band_` are accepted. The [survival
  comparison record](pfn_audit_ee75d7c.md#survival-experiment-record)
  already names the archived implementation in `c98ce86`.
* **L6.** The end-to-end RMST test replaces each of five internal ridge
  fits with explicit refits deleting every copy of one patient. Both
  tabular and hybrid paths match the reference for arm means, their
  difference and the propensity under both ridge settings.
