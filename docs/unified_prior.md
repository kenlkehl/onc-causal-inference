# A shared study generator for the causal PFN

The `SparseTabularCausalPFN` and `MultimodalTabularPFN` training presets
both read the [unified prior](../benchmarks/prior_rounds/library/unified_v3.json).
The two names ending in `_unified` use the same starting distribution.
A prior specifies how likely different data-generating mechanisms are during
training. These probabilities are design choices for experiments. They do
not estimate how common the mechanisms are in oncology.

The training mix is 50% binary, 25% continuous and 25% direct restricted
mean survival time (RMST). Each study has a single endpoint. The tabular
preset uses mixed-precision ridge, BF16 training attention when available
and FP32 attention for evaluation and prediction.

## What changes from one study to the next

1. **Patients and measurements.** The tabular adapter draws correlated
   factors, sometimes selects patients from a larger source population, and
   generates binary, ordinal, continuous, skewed, heavy-tailed and count columns.
   Measurements may be complete, randomly missing, or missing more often at
   some levels of an access factor. The tabular equations use measured inputs
   with a mean fill for missing values. The model receives missingness masks.
   Additional columns can include noisy proxies.
2. **Treatment and prognosis.** Each equation samples its own variables.
   A shared variable can affect both treatment and outcome. About 15% of
   studies randomize treatment and 5% deliberately have flat baseline risk.
   Otherwise assignment depends on a function of pretreatment inputs with
   an intercept calibrated to a sampled prevalence.
3. **Effect structure.** A separate draw chooses zero effect (15%), a constant
   coefficient (25%), varying magnitude in one direction (45%) or a reversal
   across patients (15%). Each function can combine linear terms, hinges,
   thresholds, products, trees, neural networks and random Fourier features.
   Functions can be simple even in very wide tables. These weights describe
   a structural coefficient. When early and late effects differ, survival
   time gained can reverse sign even with a common coefficient.
4. **Outcomes and observation.** Binary treatment effects operate on risk
   difference, log risk ratio or log odds ratio, with respective probabilities
   30%, 30% and 40%. Impossible risk changes are contracted jointly across
   patients. Continuous studies use an additive mean shift with normal,
   skewed or heavy-tailed errors and optional variation in the noise scale.
   Survival studies draw exponential, Weibull, delayed, waning or crossing
   event laws and a separate observation process. The model receives follow-up
   through 180, 365 or 730 days, scaled to the horizon, and an event indicator.
   The two targets are expected restricted times under each treatment.
   A contrast of 0.05 at a 730-day horizon is 36.5 days.

The same [mechanism engine](../causal_programs/unified.py) supplies the three
multimodal training streams and tabular replay. Stream A supplies eligible
v23 measurements and optionally note cadence. Stream B supplies documented
clinical and presence features. Stream C supplies eligible documented fields
from cached charts. For these streams the patient records provide the population
and measurement process. Feature extraction and practice capture can hide
part of a cause from the model. An oracle contrast given the full record can
therefore be more specific than the contrast identifiable from the visible
inputs. The record adapters reuse the original structural scores for each
endpoint. They never need to recover a hazard or a continuous response by
inverting a fitted binary risk.

The tabular sampler draws 4% of studies with one column, 12% with 2–5,
16% with 6–19, 28% with 20–199 and 40% with 200–3,500. A pool of 2–40
candidate columns is limited by the available width. The size of that pool
changes which relationships are possible. Width, assignment design, treatment
structure, measurement regime and endpoint use separate random streams.
To hold the original causal variables and factual data fixed while changing
width, use `sample_unified_study(..., num_features=1, extra_features=31)`.
Changing `num_features` alone changes the eligible pool.

### Sparse signals in wide studies

At a base width of at least `needle_min_width` (20), a study has probability
`needle_probability` (0.25) of restricting the shared pool to one or two
random, nonconstant inputs. When both sizes are possible they are equally
likely. The remaining measurements, proxies, missingness and table width
stay intact. For records, width means the number of inputs supplied by the
record adapter. Appended distractors in a paired experiment never change
eligibility. The starting tabular distribution therefore deliberately makes
0.68 × 0.25 = 17% of all studies sparse this way.

Distinguish the selected pool from the union of predictors actually used by
the assignment, prognosis and treatment equations. A randomization or null
draw can leave part or all of the pool unused. Ordinary studies can also
use only one or two predictors. The counts include instruments and exclude
columns used solely for censoring. Divide `n_needle` and
`n_wide_one_or_two` separately by `n_needle_eligible` after summing over
steps. The population audit gives the same breakdown by study type.

For example, with seed 73819001, 2,000 studies and 128 patients per study,
1,401 tables were eligible. The sampler restricted 359 of them (25.6%),
with one structural predictor in 204 and two in 155. Overall, 572 eligible
studies (40.8%) used one or two predictors. To tune this behavior, copy
the starting JSON, edit the two controls and supply `--prior-library PATH`.

## Treatment rates and untreated event risks

The probability of receiving treatment and the probability of an event
without treatment are distinct quantities. The generator independently
chooses a study-wide mean for treatment assignment across all endpoints
and a baseline risk regime for binary outcomes. The probabilities below
are controlled by `rate_tails` in the prior and stay fixed during teaching.

| Draw | Treatment probability, averaged over patients | Untreated binary event probability, averaged over patients |
|---|---|---|
| Ordinary, 80% | Uniform from 12% to 88% | Random logistic intercept, slope and risk margin |
| Low, 10% | 1% to 12% | 1% to 12% |
| High, 10% | 88% to 99% | 88% to 99% |

For each low or high draw, the rarer probability is log-uniform over
`minority_range`. For example, a draw of 0.03 corresponds to a study mean
of 3% or 97%. The intercept is calibrated on pretreatment variables.
Patients can have probabilities outside the range of the study means.
Randomized studies use one assignment probability for all patients.

For treatment, the lower bound on the rarer probability rises to at
least `min_expected_arm / N` (default 8 divided by the total patient count).
If this leaves no interval the study uses ordinary assignment and records
`size_limited`. This safeguards the expected count for the tail draw
across the full cohort. Realized counts can be smaller, especially within
subgroups or the context subset. Observed labels never trigger resampling.
Rare outcomes can include arms with no events.

For a binary risk tail the generator limits the risk margin to half the
rarer probability. It refits the intercept at every signal-strength retry
to preserve the targeted untreated mean. This leaves room for variation
even in studies with very high or low baseline risk. Impossible absolute
effects can still require contraction of the treatment function.

The audit's `rates` section distinguishes study means from patient
probabilities and reports the observed smaller treatment arm. See
`cells.propensity/low`, `cells.propensity/high` and the corresponding
`binary_baseline` entries for signal strength and missed floors.
The episode metadata include `target_prevalence`, `propensity_band` and,
for binary outcomes, `binary_baseline_band` and `target_baseline_risk`.
An ordinary binary draw has no target mean. The v1 and v2 JSON files omit
`rate_tails` and reproduce the original draws. Checkpoint resumption also
requires the original generator source hashes.

## Keeping meaningful signal

The simulator checks **patient-level oracle variation** before sampling
factual outcomes. It draws the strength of assignment, baseline prognosis
and treatment effect independently. Each gets a weak (18%), regular (57%)
or strong (25%) draw. Weak draws attenuate the coefficient and have no floor.
Deliberate randomization, flat baseline and exact zero effects are exempt
on their respective axes.

| Quantity | Regular floor | Strong floor |
|---|---:|---:|
| SD of treatment probabilities | 0.060 | 0.150 |
| SD of untreated binary risks | 0.050 | 0.120 |
| Binary treatment effect | 0.015 | 0.045 |
| SD of untreated continuous means in noise units | 0.400 | 1.000 |
| Continuous treatment effect in noise units | 0.150 | 0.500 |
| SD of untreated RMST as a fraction of the horizon | 0.040 | 0.100 |
| RMST treatment effect as a fraction of the horizon | 0.012 | 0.040 |

The table gives ordinary floors. On a treatment tail, multiply the
propensity floor by the rarer treatment probability divided by the upper
end of `minority_range`. On a binary risk tail, use the analogous untreated
outcome factor for the baseline and effect floors. For example, at 3% risk
with a 12% upper end, the regular untreated risk SD floor is 0.0125.
This reduces pressure to create extreme coefficients to clear an absolute
threshold. The effective floor and any scale adjustment are in `meta.signals`.

The treatment check uses the SD of the absolute-scale patient contrasts for
a varying coefficient and the magnitude of the mean contrast for a constant
coefficient. For example, a constant odds ratio can yield different risk
differences across patients. A predictor that changes only baseline risk
keeps its prognostic or confounder role. An effect modifier changes the
coefficient on the chosen treatment scale. CATE supervision and the reported
variation use the absolute scale in either case.

The generator tries up to six strength settings while keeping patients,
variable support, endpoint, structural category and treatment scale fixed.
It accepts the first setting that reaches the target, otherwise keeps the
largest achieved signal and flags the miss. This preserves rare predictors
and other difficult designs. The floors are soft. Very high propensities,
rare exposures and bounded risks can still make learning difficult.
The simulation uses the study's pretreatment covariate distribution,
including query covariates, to standardize functions and set intercepts.
Changing the enrolled population can change the resulting equations.
Observed treatment and outcome labels never choose the signal strength.

Look at `meta.signals` on a generated episode and
`n_signal_{propensity,baseline,effect}_{targeted,retried,missed}` in tabular
training metrics. Sum counts across steps before computing miss rates.

## Online teaching

The [teaching policy](../oci/tabular_pfn/teaching.py) learns a distribution
of training studies during a single tabular run. Add `--outer-loop` to load
the [default schedule](../benchmarks/prior_rounds/outer_policy.json), or
pass `--outer-loop PATH` for a custom JSON schedule. Omit the flag for
fixed sampling. Use fresh output directories.

```bash
python -m oci.tabular_pfn.cli train --preset SparseTabularCausalPFN \
  --outer-loop --run-dir artifacts/tabular-adaptive --device cuda

# After an interruption, the checkpoint supplies the policy and its schedule.
python -m oci.tabular_pfn.cli resume --preset SparseTabularCausalPFN \
  --run-dir artifacts/tabular-adaptive --device cuda
```

The student is the PFN. The teacher chooses study characteristics. The
teacher gets credit for improving the student on difficult examples.
For example, more training on true nulls might help the student stop
inventing patient differences in wide tables. The most useful training
cases can look different from the cases where the student makes mistakes.

1. **Draw one batch.** Independently for each study, use the original
   distribution with probability 0.20. Otherwise draw from the current
   policy. The policy controls sparsity in wide studies, randomization,
   missingness, treatment effect structure, binary effect scale, survival
   pattern and censoring. Endpoint proportions, widths, operator weights
   and signal safeguards stay fixed.
2. **Measure the student.** Every fourth optimizer step, select the next
   block of the [fixed feedback panel](../oci/tabular_pfn/policy_feedback.py).
   Score its 24 studies before and after the optimizer step, keeping patients,
   factual labels, censoring and case weights identical. Only the ordinary
   training batch supplies gradients. The feedback studies use separate
   equations and seeds. They are training data and stay separate from
   validation and test data.
3. **Emphasize current errors.** Within each endpoint and objective, split
   half the weight equally among applicable cases and the rest in proportion
   to their loss L before the update plus 0.0001. Reward is the weighted
   mean of `log((L_before + 0.0001) / (L_after + 0.0001))`. Average
   the five objective rewards equally, then average across active endpoints.
   Unchanged errors earn zero even on the hardest cases.
4. **Update every 1,000 steps.** The global batch is one action. For a
   category with probability p, its logit score is the observed count
   minus p times the number of eligible policy draws. Exclude frozen draws
   and inapplicable choices, such as a binary link in an RMST study.
   Multiply the score by reward minus a moving average of earlier rewards.
   The mean over 250 probes estimates a one-step policy gradient
   (REINFORCE). The policy needs no gradients through the simulator.
5. **Limit drift.** Skip an axis if any enabled category has fewer than
   24 visits. Scale each gradient by its estimated standard error, remove
   the first unit of magnitude and cap the remainder at two. Start with a
   logit step size of 0.08. Reserve half of each original probability
   as a floor, keep disabled categories off and halve the step until the
   sum of new-to-current categorical KL divergences is at most 0.005.

The teacher learns the immediate value of a batch conditional on the
current PFN and optimizer. Long-delayed gains, interactions among choices
and changes in difficulty over training may be missed. The uncertainty
scaling is a noise heuristic because consecutive updates share a training
trajectory. A positive reward does not establish generalization. The
feedback generator itself encodes assumptions, including a limited range
of table widths and survival mechanisms. Repeated exposure to fixed cases
can also favor choices specific to those cases.

### What the feedback panel measures

Each of 32 blocks contains four base studies per active endpoint. The four
laws give zero effect, a constant nonzero effect, varying benefit and an
effect that reverses direction. Each pair of flat and varying studies
includes both randomized and observational assignment. The design crosses
assignment with effect law over successive blocks. A narrow table has
one, two, four or eight columns. Its paired copy has 32 or 256 columns
after padding and shuffling. Both copies share the context patients,
query patients, treatment, outcomes, censoring and true targets.

There are 384 context patients and 128 queries per study. The generator
checks the actual variation of untreated outcomes, observational propensities
and treatment effects before admitting each case. Constant effects are
defined on the predicted scale, including absolute risk difference and
RMST difference as a fraction of the horizon. The 768 cases in the joint
recipe include 384 pairs. A probe visits one block and the panel repeats
every 128 optimizer steps. The probe interval and block count are configurable.

| Objective | Loss on query patients | Eligible studies |
|---|---|---|
| Untreated outcome | Mean squared error of the untreated arm mean | All |
| Treatment assignment | Mean squared error of the predicted propensity against the true probability | All |
| Genuine heterogeneity | Variance of the error in predicted treatment effect | Varying and reversing |
| False heterogeneity | Variance of the predicted treatment effect | Zero and constant nonzero |
| Average benefit | Squared error in the average predicted effect | All |

For the last three scores, variation and average benefit are evaluated
separately. A constant prediction can get the mean right while missing
every difference between patients. A prediction with the correct spread
but the wrong patient ordering incurs a large centered error.

**Gain over a constant prediction** is the MSE from giving every patient
the model's own average predicted effect for that study, minus the MSE
from its individual predictions. The mean bias cancels. Equivalently,
gain equals the variance of the true effect minus the variance of the
prediction error. Positive values favor individual predictions. Zero is
a tie, and negative values favor the constant. On a true null the gain
is the negative variance of the predictions. No ratio by a near-zero
true variance is needed. The raw difference of observed treatment-arm
means remains a separate comparator.

### Recover and inspect a run

The checkpoint carries the schedule, policy, moving baseline and partial
round observations. Resume checks the starting prior, generator and
teacher code hashes and training settings. All ranks share one policy.
Workers defer prefetch across an update. Monitoring continues to use
the fixed starting prior.

Use `panel_blocks` in custom schedules, with a positive multiple of eight.
The eight cases per endpoint belong to the panel design. A checkpoint
whose schedule specifies `cases_per_endpoint` requires its original
teacher code to resume because it carries a different reward history.

* `metrics.jsonl` records the policy round, active policy hash, number
  of original draws, and reward at probe steps. The `teacher/<endpoint>/`
  keys include each objective's loss and reward and mean gain over the
  constant for narrow and padded studies. Compare the same block across
  cycles to hold the case mix fixed.
* Each tabular training step records `study_norm_gain_vs_constant` by
  episode seed and its average `norm_gain_vs_constant`. Continuous errors
  are measured in context standard deviations, binary in risk units and
  RMST in fractions of the horizon. Gains are differences of squared errors.
  The ordinary monitors report per-study diagnostics in `eval_study_diagnostics`,
  `eval_smallp_study_diagnostics` and `eval_large_study_diagnostics`.
  These rows use native units and include gains over flat predictions
  for prognosis and propensity too. The student loss and checkpoint
  selection rule are unchanged.
* `teaching/update_NNN.json` gives per-probe losses, weights, choices
  aggregated by category, gradients and the proposed distribution. Each
  probe records its block and before/after score matrices. Rows follow
  `endpoints` and columns follow `cases` (law and padding flag).
* `teaching/prior_NNN.json` is the distribution after update NNN.
  `current.json` is ready for the next step. The final proposal may
  never have supplied a training example.
* `teaching/trained_prior.json` contains the adaptive component used at
  the checkpoint step. To test that distribution on records, copy this
  snapshot to a stable path and pass it to multimodal training with
  `--prior-library PATH`. The multimodal preset uses the fixed starting
  prior by default. It does not run the tabular teacher or mix in replay
  of the original distribution when using a snapshot.

## Compare candidates

Run the population audit on a candidate file. The second draw set conditions
on width one and a binary outcome, then retains complete binary predictors.
Its counts have a different denominator from the ordinary mix.

```bash
python -m oci.tabular_pfn.unified_audit \
  --studies 6000 --patients 256 --single-draws 6000 --seed 73819001 \
  --out profile.json
```

Check the adaptive policy against a fixed control with the same starting
prior, model, seed and optimizer budget. This trains two small CPU networks
for 100 updates each, saves at step 50, resumes and evaluates both.
The pilot compresses the schedule to 25 steps per round, probes every step,
uses 96 context patients, 32 queries and at most 64 columns for feedback,
and requires three visits. The adaptive run pays for extra forward passes.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m oci.tabular_pfn.unified_challenge \
  --adaptive-pilot --pilot-dir pilot-42 --training-seed 42 --context 200 --query 64 \
  --blocks 16 --seed 31103257 --out comparison-42.json
```

For a comparison of two fixed priors omit `--adaptive-pilot`. The default
reference in that mode is the Round 1 prior. To test a new candidate, copy
the JSON to a new version, give it a new name and round, and adjust specific
parameters. Supply `--prior` to the audit and `--reference-prior` and
`--candidate-prior` to the pilot. The input files and generator sources are
hashed. Training resumes require the same prior and generator sources.
Use a new run directory when changing them.

For two existing tabular runs, substitute `--reference RUN_A --candidate RUN_B`
for `--pilot-dir` and omit `--training-seed` and `--adaptive-pilot`. The comparison checks the
architecture, step count, initialization source, training seed, learning
schedule and study sizes. Keep endpoint proportions and role-hint policy
fixed for comparisons of the mechanism generator.

The [development challenge](../oci/tabular_pfn/unified_challenge.py)
has its own equations. Two equally represented patient groups have untreated
means of 0.20 and 0.60. In a positive binary study, constant risk difference
gives benefits of 0.10 and 0.10, constant relative risk gives 0.05 and 0.15,
and constant odds ratio gives approximately 0.090 and 0.110. Benefits can
also favor the lower-risk group, occur exclusively in the higher-risk group,
or reverse direction. Each nonzero law shares a mean contrast of +0.10
or −0.10 within a block. Every block includes an exact zero, randomized
and confounded assignment, and identical cases with 31 extra noise columns.
Continuous outcomes add noise. Survival outcomes mix very early events with
survival beyond the horizon and use arm-dependent censoring.

Compare CATE RMSE to zero effect and to giving everyone the model's own
mean predicted effect. Check group ranking, false variation on constant
contrasts, and calibration of the predicted high-minus-low group contrast
with a regression through the origin. Paired intervals resample whole
patient blocks and condition on the trained models and the challenge laws.
They exclude uncertainty across training runs or new mechanism families.

For a decision about using the teacher in production, predeclare
a primary improvement and acceptable losses on other endpoints and width
groups. Repeat with multiple training seeds, then check promising candidates
on independently authored, unsealed validation mechanisms. Repeated pilots
become development data. Keep the final reserve separate. The two commands
above neither use the sealed benchmark nor update the Round 1 ledger. The
grammar-specific optimizer remains available for its original schema.

### Fixed versus adaptive CPU pilot

Three matched pairs used the [v2 prior](../benchmarks/prior_rounds/library/unified_v2.json)
and training seeds 42, 117 and 231. Use the
`--adaptive-pilot` command above with `--context 128 --query 48 --blocks 24
--seed 50551`, specify v2 via `--candidate-prior` and use each training seed
with fresh paths. The table averages
patient-level treatment-effect RMSE across the three runs per method.
The constant comparator gives each patient the adaptive model's mean
predicted effect for that study. Binary error is in risk units, continuous
error in native units and RMST error in fractions of the horizon.

| Endpoint | Fixed | Adaptive | Constant | Adaptive, one column | Constant, one column | Adaptive, 31 distractors | Constant, 31 distractors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary | 0.1542 | 0.1545 | 0.1175 | 0.1030 | 0.1063 | 0.1921 | 0.1278 |
| Continuous | 0.1220 | 0.1221 | 0.1170 | 0.0972 | 0.1082 | 0.1424 | 0.1252 |
| RMST | 0.1536 | 0.1533 | 0.1213 | 0.1053 | 0.1118 | 0.1889 | 0.1301 |

Fixed and adaptive sampling had similar errors. With one column, the
adaptive model beat its constant comparator on average for each endpoint.
Adding 31 distractors to the same patients reversed that result for all
three. For binary studies with a flat true effect, the average within-study
SD of predicted effects rose from 1.2 to 13.7 percentage points.

Each pilot used 300 training studies over 100 optimizer steps. Only the
first three of four proposed updates could affect training. Of 900 study
draws across three adaptive runs, 225 preceded the first update and
120 subsequent draws used the original distribution for replay. Replaying
the remaining 555 draws with identical patient counts and seeds under
both policies produced changes to only eight studies. The changes involved
the binary scale twice, treatment effect structure three times, sparse
support once and missingness twice. The last active sparse-draw probability
was 25.2%, 21.9% and 24.1% across the three seeds.

This pilot verifies the feedback calculation and shows that distraction
remains a problem. It gives little evidence about adaptive sampling at
production scale. The panel adds 48 forward passes per probe. With probing
at every step, these tiny CPU runs spent about 4.6 times as long in training
as the fixed controls. The production schedule probes every fourth step
and distributes the panel across GPUs. Its overhead remains unmeasured.

### Historical replay

`--historical-families` selects the archived family equations.
`--preset SparseTabularCausalPFN_programs_round01` reproduces the named
Round 1 recipe. A `prior_library_v1` file selects the archived grammar
and template sampler. These paths are isolated in `historical_families.py`
and `historical_programs.py`. The low-level `PriorConfig()` record retains
the original defaults for archived checkpoints. In Python, use
`PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"])` for the
current joint recipe. The default study sampler uses the unified prior.

## Initial measurements with the fixed v1 prior

These results use [unified_v1.json](../benchmarks/prior_rounds/library/unified_v1.json)
without forced sparse draws. To repeat them, specify that file with
`--prior` for the audit and `--candidate-prior` for the fixed pilot.

On 6,000 studies of 256 patients, the exact-zero fractions were 13.2% at
1–5 columns, 14.1% at 6–19 and 14.6% at 20 or more. Among 823 complete
single-binary-predictor studies in the separate probe, 122 had zero effects.
The other 701 produced 687 distinct pairs of subgroup contrasts rounded
to 0.1 percentage point. The largest repeat count was four. Counting
distinct pairs detects repeated numbers. It cannot establish diversity of
underlying causal assumptions.

| Signal | Draws with a floor | Retried | Below floor after retries |
|---|---:|---:|---:|
| Assignment | 4,216 | 876 | 242 (5.7%) |
| Baseline outcome | 4,645 | 1,335 | 112 (2.4%) |
| Treatment effect | 4,242 | 1,253 | 120 (2.8%) |

Among the single complete binary predictors the respective miss rates were
20.6%, 10.6% and 4.5%. With a single rare predictor, even a large coefficient
can move the probabilities for only a few patients.

The table below averages challenge RMSE across training seeds 42, 117 and
231 with the CPU settings above. The constant comparator assigns the
unified model's mean prediction to all query patients in that study.
Continuous errors use native units. RMST errors are fractions of the horizon.

| Endpoint | Round 1 | Unified | Unified constant |
|---|---:|---:|---:|
| Binary | 0.1385 | 0.1466 | 0.1091 |
| Continuous | 0.1065 | 0.1127 | 0.1092 |
| RMST | 0.1369 | 0.1441 | 0.1132 |

The unified pilot had higher error in all nine comparisons. In the binary
challenge its RMSE was 0.0936 with one column and 0.1846 with 31 additional
noise columns. The corresponding constant errors were 0.1024 and 0.1154.
The immediate research question is whether a sufficiently trained model
can suppress false heterogeneity as irrelevant inputs accumulate. These
small pilots justify keeping the candidate experimental. They do not
establish how a full-size model would perform.
