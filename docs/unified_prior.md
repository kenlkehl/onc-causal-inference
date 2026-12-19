# The study distribution for the causal PFN

A study is one prediction problem. The model sees context patients with their
observed treatments and outcomes, then predicts both arm means for new
patients. The simulator knows the two true means and can score the difference
directly. A *prior* is the distribution of these problems during training.

`SparseTabularCausalPFN` and `MultimodalTabularPFN` use the same experimental
[fixed distribution](../benchmarks/prior_rounds/library/unified_v5.json).
The suffix `_unified` is a compatibility alias. The default draws 50% binary,
25% continuous and 25% direct restricted mean survival time (RMST) studies.
These probabilities describe training design. The full-scale
[comparison](#compare-candidates) remains a prerequisite for promotion.

## What changes from one study to the next

1. **Patients and measurements.** In 70% of tabular studies the generator draws
   correlated patient factors, sometimes with selective enrollment. In the
   remaining 30% it draws the core and distractor columns independently,
   choosing evenly between balanced binary, variable-prevalence binary and
   normal measurements. Proxies and clinical measurement processes can add
   dependencies to either population. Tabular features can be
   binary, continuous, ordinal, count, skewed, heavy-tailed or grouped into
   one-hot indicators. Dependence can include nonlinear parent-child effects.
2. **Structural roles.** Three equations describe treatment assignment,
   prognosis and the treatment coefficient. Their inputs can overlap.
   The generator combines linear terms, hinges, thresholds, trees, products,
   small nonlinear networks and Fourier terms. Some studies include conjunctions
   and interactions with linear main effects removed. Knots use the realized
   inputs. A cyclic permutation checks that each labeled input affects its
   equation with other inputs and coefficients held fixed.
3. **Clinical complications.** Hidden common causes can affect treatment
   and prognosis together, including when an observed variable predicts
   assignment alone. Other studies observe a collider of two distinct
   latent causes. Additional measurements include utilization, bursts,
   dropout, access, noisy proxies, partially observed alternative encodings
   and similarity scores. Utilization depends on severity and access.
   Access can affect treatment and severity can affect prognosis. Documented
   unknowns derive from missing measurements. Structural role labels describe
   direct parents. Proxies, fragments and similarity scores can help recover a
   parent, so the role classifier, screeners and hint sampler omit their labels.
   Every measurement type uses the study's observation regime.
4. **Observation.** A latent value can influence its own chance of being
   observed. A missingness indicator can itself enter assignment or prognosis.
   The causal equations and proxy parents use the underlying values. The model
   receives measured values and masks, which can include recording error,
   heavy missingness and explicit unknown status. The tabular sampler protects
   two observed context rows per masked column when possible. This does not
   guarantee meaningful variation.
5. **Outcomes.** Binary studies use risk differences (30%), risk ratios
   (30%) or odds ratios (40%). Continuous studies vary the measurement scale,
   residual distribution and variance. Survival studies include exponential,
   Weibull, delayed, waning and crossing hazard effects, with complete,
   administrative, independent, treatment-dependent or covariate-dependent
   follow-up. Training targets the area under each survival curve up to the
   study horizon as a fraction of that horizon. Prediction reports days.

Treatment coefficients are exactly zero in 15% of draws, constant nonzero
in 25%, varying in one direction in 35% and sign-changing in 25%. In 70%
of sign-changing draws the crossing falls between observed levels near
a random 20th–80th percentile. The other 30% use the 30–70% portion
of the observed range, which allows rare subgroups. A record
with no usable predictor may require a constant equation. The modifier label
refers to the coefficient on the selected structural scale. A constant odds
ratio can produce a larger risk difference in a patient at higher baseline
risk. A constant hazard ratio can also produce different gains in days.
`is_structural_constant` describes the coefficient. `is_constant_cate` and
`is_null_hte` describe variation of the arm difference on the prediction scale.

### Sparse signals in wide studies

| Candidate columns | Probability |
|---|---:|
| 1 | 4% |
| 2–5 | 12% |
| 6–19 | 16% |
| 20–199 | 28% |
| 200–3,500 | 40% |

In 25% of eligible tables (at least 20 columns), the generator limits the
three equations to one or two potential parents. Assignment, prognosis and
modification can use different subsets. Other studies can have 15–40 shared
confounders when enough columns are available. These are conditional sampling
rules. Realized counts depend on randomization, baseline variation and width.

### Checking realized coverage

The v5 library proposes reserving one, two or three inputs for the
treatment coefficient with probabilities 10%, 28% and 9%. These choices
are mutually exclusive. The remaining 53% use ordinary support selection.
Reservation requires at least one other eligible column, and preserves
the narrow signal, dense and forced utilization designs. The generator
reserves the inputs before choosing the baseline and assignment parents
even for constant and zero controls. The reserved variables only enter
a varying treatment coefficient. Pairs and triples enter jointly as a
product, sometimes after removing the linear projection on the inputs.
Directly disjoint roles still allow statistical association.

For complete observational designs with a varying prognosis, the same
eligibility rules allow a separate 60% draw for a measured adjustment
set. Assignment and prognosis share one or more columns, and each gets
its own function. These draws exclude hidden common causes, collider
augmentation and tabular extraction errors. The treatment coefficient
can be null, constant or heterogeneous. No observed treatment or outcome
is used to accept or reject studies.

The audit reports joint counts under `cells.*.realized_coverage`, including
separate modifiers, pairs with substantial effects in both directions and
measured nulls with positive or negative baseline imbalances. For the
latter, expected crude bias is computed from the covariance of true
untreated risk and assignment probability divided by the product of
the marginal arm probabilities. The diagnostic margins are 0.03 risk
difference, 0.2 noise SDs or 0.03 of the RMST horizon.

To reproduce the [matched analysis](pfn_v5_mechanism_review_2026-12-18.md)
on the same 12,000 seed and context-size draws, run
`PYTHONPATH=. python scripts/compare_pfn_prior_coverage.py > /tmp/coverage.jsonl`.
The comparison emits study-level summaries and does not load a checkpoint.

The record adapters use the same structural equations on available record
columns. Cached records cannot reveal a missing lab's true value. The record
generator samples donors, using severity strata where available, while the
network still sees a missing measurement. This is a modeling assumption.

## Treatment rates and untreated event risks

Treatment prevalence and untreated binary risk each have a 20% chance of
a tail draw. The rarer class has a log-uniform target between 1% and 12%,
subject to at least eight expected patients in the smaller treatment arm
and four expected events or non-events under control. These constraints use
only the context count. For an 80-patient context the minima are 10% and 5%.
An infeasible tail request falls back to an ordinary draw.

The intercept fits the target mean on context predictors. No treatment or
outcome labels are redrawn to meet a quota. Inspect actual overlap in each
study. Both arms must fit inside the probability range even after conversion
to float32. Risk-difference and risk-ratio draws share one feasible multiplier
for either sign throughout a study. Reversing direction around the same
untreated risk reverses the absolute probability change. An odds-ratio
contrast is symmetric on its link scale.

## Keeping meaningful signal

Randomization, flat prognosis and true null effects are deliberate controls.
For the other equations the generator independently requests weak (18%),
regular (57%) or strong (25%) variation. It measures the standard deviation
of oracle quantities, or the absolute mean effect for a constant coefficient.
Continuous signals use noise units and survival signals use fractions of
the horizon. Tail targets scale with the rarer class. For binary baseline
risk the strong target also respects the probability remaining above the
safety margin.

The generator can increase strength up to six attempts while holding parents
and mechanism type fixed. It retains the strongest draw if the target is
unreachable and records the miss. Use the audit to check both requested and
realized diversity, including empty arms, constant outcomes, arm risks,
contrast contraction, signed effects and inactive roles.

```bash
python -m oci.tabular_pfn.unified_audit --studies 2000 --patients 80 \
  --queries 128 --single-draws 4000 --out /tmp/unified-profile.json
```

## Online teaching

The teacher is off by default. `--outer-loop` enables an experiment with
[these settings](../benchmarks/prior_rounds/outer_policy.json). The teacher
can change the probabilities of sparse support, randomization, missingness,
coefficient structure, binary scale, survival pattern and censoring.
The endpoint mix, patient counts, operator set and clinical options stay fixed.
Each training study retains a 20% chance of direct sampling from the original
distribution.

### What the feedback panel measures

Each 32-step window begins and ends with predictions on the same feedback
block. The teacher records all sampled actions in between, excluding direct
replay. Each endpoint has zero, constant, varying and reversing examples.
Narrow and padded copies share patients, labels and masking of the original
features. Added distractors use the same missingness probability. Blocks
vary assignment, event prevalence, feature distribution and outcome law.
The default panel covers 80, 384, 1,000, 5,000 and 20,000 context patients.
Padded cases can reach 3,500 columns. A roughly two-million-cell cap keeps
the two largest dimensions from occurring together. The feedback panel
is training data.

The teacher measures changes in baseline, propensity, mean effect, variation
around the mean and spurious variation under constant benefit. It gives
difficult cases more weight using the starting predictions. True nonconstant
effect variance supplies a common scale for both variation scores. Each
endpoint's reward is compared with other windows of the same context size
in its 1,024-step round. When no match exists, the other windows supply the
baseline. Continuous baseline error uses a unit scale and bounded outcomes
use 0.25. Padded columns follow the same distribution and masking process
as their narrow counterparts. The training context limit caps the panel. Action counts are centered on their expected counts, with separate
rewards for the endpoints that generated those actions.

Every 32 windows the policy proposes a joint update. The categorical
gradient accounts for the current sampling probabilities, with a single
signal-to-noise check per axis. The update respects minimum
visit counts, a summed KL limit of 0.005 and a floor of half each initial
probability. Optimizer momentum and correlated studies can still blur credit
assignment. Changing the distribution can also alter calibration. A better
teacher reward alone cannot establish a better patient predictor.

### Recover and inspect a run

The checkpoint includes the current sampling probabilities, any partial
window, baseline panel scores, action counts and policy code hashes. Resume
requires matching generator and policy code. Inspect `teaching/update_NNN.json`
for the per-window data and `teaching/trained_prior.json` for the last
distribution actually used. A snapshot alone omits the training trajectory
and the replay mixture.

## Compare candidates

Use the same model, optimizer schedule, seed and endpoint mixture for both
arms. The matched control preserves the historical family weights, modality
blocks, missingness and width settings while using the current mixed-outcome
architecture and training schedule. Train both from scratch in separate directories.

```bash
python -m oci.tabular_pfn.cli train --preset SparseTabularCausalPFN_round01_control --run-dir REFERENCE_RUN
python -m oci.tabular_pfn.cli train --preset SparseTabularCausalPFN --run-dir CANDIDATE_RUN
```

The narrow one-variable panel remains useful for debugging. The larger panel uses its own structural
equations, shared RMST sampling utilities and matched patients with 8, 32,
512 and 2,000 columns. Multiple binary columns share the subgroup
indicator's margins and masking law. Each seed varies the risk and
assignment equations and draws a main, threshold, smooth or pair
modifier. Within an endpoint and seed, the treatment laws share factual
random draws and the same baseline and follow-up parameters. Treatment
strengths vary across seeds. Binary studies use a risk difference, risk
ratio or odds ratio. Their parameters guarantee feasible risks without
adjusting the entire cohort to its most extreme patient. The raw rows
include the modifier form, binary link and strength of one unit of
contrast. A constant coefficient on a relative scale can imply different
absolute benefits for different patients.

```bash
python -m oci.tabular_pfn.unified_challenge --clinical \
  --reference REFERENCE_RUN --candidate CANDIDATE_RUN --device cuda \
  --context 1000 --query 128 --blocks 25 --out /tmp/clinical-panel.json
```

The promotion screen requires complete fixed 45,000-step GPU runs trained
from scratch with matching seeds, architecture and budgets. In each of the
twelve endpoint-by-width comparisons the candidate must have no higher CATE
RMSE, arm RMSE or mean predicted effect SD on studies with constant patient
benefit. Report the gap calibration slopes and paired intervals by seed as
descriptive diagnostics. The screen uses point estimates. Passing this screen is a comparison on synthetic
data. It cannot establish calibration on clinical records.

### Rolling rounds

Use `python -m oci.rounds library profile --round 1 --library benchmarks/prior_rounds/library/unified_v5.json`
for an exploratory profile. The versioned draft and a registered round library
are separate. A unified freeze requires the matching library in the round
workspace, current tabular and record profiles, and a verified
`library optimize --matched-report PATH` decision. Repeat the flag to
compare candidates. The first control is the historical Round 1 library.
Subsequent controls use the preceding frozen distribution.

Unified rounds calibrate `unified_structural_complexity_v2` on seeded draws.
The score adds log₂(1 + unique parents) across the study and log₂(1 + parents)
plus log₂(1 + distinct nonlinear operator families) for each active equation.
A fixed synthetic input panel probes submitted expressions for sensitivity to
each parent and to removing operators. Padding, dead terms and constants
earn no credit. Live plugins and unrepresented operator classes are flagged
as outside support. The finite probe can miss rare branches. Both tabular
and record programs use the same rule and frozen thresholds.
The historical grammar uses its own description-length thresholds.

### Fixed versus adaptive CPU pilot

Three matched pairs used the [v2 prior](../benchmarks/prior_rounds/library/unified_v2.json)
and training seeds 42, 117 and 231 before the v4 clinical mechanisms
and the window-based teacher. These are historical results. The table averages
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
as the fixed controls. The cost of the 32-step schedule on GPUs remains unmeasured.

### Historical replay

`--historical-families` selects the archived family equations.
`--preset SparseTabularCausalPFN_programs_round01` selects the named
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
