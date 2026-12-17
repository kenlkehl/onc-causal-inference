# A shared study generator for the causal PFN

The experimental presets are `SparseTabularCausalPFN_unified` and
`MultimodalTabularPFN_unified`. Both read the
[unified prior](../benchmarks/prior_rounds/library/unified_v1.json).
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

## Compare candidates

Run the population audit on a candidate file. The second draw set conditions
on width one and a binary outcome, then retains complete binary predictors.
Its counts have a different denominator from the ordinary mix.

```bash
python -m oci.tabular_pfn.unified_audit \
  --studies 6000 --patients 256 --single-draws 6000 --seed 73819001 \
  --out profile.json
```

Reproduce one pair of CPU pilots. This trains two small networks for 100
updates each, saves at step 50, resumes, and evaluates both. Use fresh
output paths. Each pilot directory holds local checkpoints.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m oci.tabular_pfn.unified_challenge \
  --pilot-dir pilot-42 --training-seed 42 --context 200 --query 64 \
  --blocks 16 --seed 31103257 --out comparison-42.json
```

The default reference is the Round 1 prior. To test a new candidate, copy
the JSON to a new version, give it a new name and round, and adjust specific
parameters. Supply `--prior` to the audit and `--reference-prior` and
`--candidate-prior` to the pilot. The input files and generator sources are
hashed. Training resumes require the same prior and generator sources.
Use a new run directory when changing them.

For two existing tabular runs, substitute `--reference RUN_A --candidate RUN_B`
for `--pilot-dir` and omit `--training-seed`. The comparison checks the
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

For hill climbing, change a small number of parameters per round. Predeclare
a primary improvement and acceptable losses on other endpoints and width
groups. Repeat with multiple training seeds, then check promising candidates
on independently authored, unsealed validation mechanisms. Repeated pilots
become development data. Keep the final reserve separate. The two commands
above neither use the sealed benchmark nor update the Round 1 ledger. The
grammar-specific optimizer remains available for its original schema.

## Initial measurements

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
