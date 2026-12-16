# Frozen-backbone survival curve diagnostic

For the shared PFN trained across all three outcomes, see the
[matched survival experiment](matched_survival_comparison.md).
This page describes the separate diagnostic head trained on fixed features.

For each patient the model predicts two survival curves from treatment initiation.
The comparison at a landmark has two useful units. Subtracting the survival
probabilities gives a difference in percentage points after multiplying by 100.
Subtracting the areas under the curves gives a difference in expected days alive
through that landmark. A positive difference favors treatment 1 for this endpoint.

Consider two therapies with identical expected days alive through year one. Early
harm and late benefit can cancel in that integral, even if the probability of being
alive at year one differs appreciably. The pilot tests whether predicting the
entire trajectory helps recover the timing and size of such effects.

This is a synthetic research experiment with one absorbing event, binary
treatment assigned at baseline and right censoring. The estimates describe
averages conditional on covariates. They do not reveal when a particular person
would die under each treatment or which treatment that person should receive.

The [three-arm pilot](joint_survival_comparison.md) used an earlier version
of this head. Its weights require explicit historical replay and cannot
substitute for a fresh fit on these features.

## Time scale and follow-up

A study can supply durations in days, weeks, months or years. Specify the unit.
One week is seven days, one study year is 365 days and one month is 365/12 days.
For actual dates, compute elapsed days using the calendar. The pilot's five-year
endpoint is exactly 1,825 days. A five-calendar-year anniversary can fall later.

The model has **28 intervals per treatment**. During the first six months it
uses 30-day intervals, then intervals of about 45 days through year one, about
60 days through year two and roughly quarterly intervals thereafter. The
[exact endpoints](../oci/tabular_pfn/survival_curve.py) include 180, 365, 730,
1,095, 1,460 and 1,825 days. Each patient gets a positive rate for each arm and
interval. A single network evaluates all 56 positions. Its weights are shared
across times and arms. It receives interval end, log time and width. Treatments
may have different hazards in every interval.

A request for days 47, 365 and 1,825 reads one pair of curves. Day 47 includes
30 days of the first rate and 17 days of the second. Changing the list of
landmarks leaves the predicted curve intact. At a grid edge the current diagnostic uses follow-up only through that
edge. For a fractional interval the estimated rate uses the containing
interval, so it can depend on observations through the end of that interval.
Observations past 1,825 days are censored there. The pilot rejects later
landmarks. Extending that range calls for training examples and evaluation at
the additional durations, along with an updated grid and checkpoint.

Each prediction reports how many context patients in each arm are under
observation and event-free just before the landmark. A zero count flags
extrapolation for that arm, even if its last observed time is an event. A count
below ten in either arm triggers an additional descriptive warning. Ten is a
display convention. These arm counts cannot establish support for the specific
covariate profile. A model can predict five-year outcomes from two years of
data by relying on training assumptions about the unobserved tail. A fitted
curve alone cannot validate those assumptions. See [Tian and colleagues on
choosing the RMST time window](https://pubmed.ncbi.nlm.nih.gov/32061098/).

## Where the foundation model enters

The [experimental wrapper](../oci/tabular_pfn/survival_curve.py) delegates
binary and continuous studies to the original mixed model. The curve pilot
uses a frozen mixed tabular checkpoint. Its only trained parameters belong
to a 23,905-parameter survival head. The pilot measures the incremental value
of a time-dependent head and its inputs. It leaves the production training
recipe, checkpoint and multimodal path unchanged.

1. The context supplies pretreatment features, treatment, observed duration
   and event indicator. Query patients supply pretreatment features alone.
2. In each interval the encoder counts failures, observed person-time,
   patients still at risk and censoring. It computes arm-wide summaries,
   summaries weighted toward similar patients and two regularized regressions
   on interval event residuals. Screening uses baseline information and
   the first interval. The kernel uses all selected columns. Local counts
   are scaled to the effective number of patients still at risk, with
   separate exposure-weighted regression fits for each risk set.
3. For each context patient, subtract the expected event count under the
   pooled rate in the first interval from the number of observed events
   in that interval. The continuous
   channel of the frozen PFN takes this residual as its outcome. Its
   predicted mean, standard deviation and treatment probability enter the
   survival head. These features carry no survival uncertainty guarantee.
   Averaging over both treatment codings removes dependence on the arm labels.
4. A masked transformer layer attends to the current and previous intervals
   for both arms.
   The readout evaluates each arm in turn with the same weights. There is
   no common hazard ratio across time and no imputed time after censoring.
   The pilot uses the original model's continuous channel on an experimental
   target. A separate ablation measures what this adds.

## Objective

For an interval with daily rate $r$, observed duration $e$ and event indicator
$d$, the negative event log likelihood is $r e - d \log r$. Sum these terms
over intervals on the received arm and average across query patients. A death
on the right endpoint belongs to the interval ending there. An early censor
contributes exposure until censoring and zero thereafter. The network's rates
are per year and are divided by 365 for this calculation.

The event likelihood relies on censoring being independent of event time given
the recorded predictors and treatment. Differential censoring can leave very
little information in a subgroup even under that assumption. Causal use would
also require defensible treatment comparability, positivity, consistency and
an appropriate time origin. Unrecorded confounding or informative loss to
follow-up can invalidate a real-data analysis.

Within an interval of length $w$ and starting survival $S$, the next survival
probability is $S \exp(-r w)$ and the incremental restricted mean is
$S (1-\exp(-r w))/r$. The implementation uses the continuous limit near
zero. This is a piecewise exponential model with exact partial exposure and
integration. [Kvamme and Borgan](https://pmc.ncbi.nlm.nih.gov/articles/PMC8536596/)
describe the underlying likelihood.

Synthetic studies supply oracle probabilities and restricted means in both
arms. For an error in restricted mean at horizon $h$, divide the error in days
by $h$ before squaring. The pilot uses the following fixed coefficients.

| Component | What is averaged | Weight |
|---|---|---:|
| Observed negative log likelihood | Received arm and recorded follow-up | 1 |
| Survival squared error | Both arms at all 28 endpoints | 4 |
| Restricted mean squared error | Both arms at six landmarks | 8 |
| Treatment difference squared error | Difference between arm errors at the same six landmarks | 16 |

The training loss uses oracle labels only through endpoints with observed
support in both context arms. The overall development error includes
extrapolation. Read the support-stratified results in the evaluation
summary before interpreting a late prediction. Real records supply only
the factual event likelihood.

The factual term scores outcomes among people who received each treatment.
When a confounder is hidden, the event distribution in that group can differ
from the distribution under an intervention, even with complete follow-up.
The factual and oracle terms can then pull in different directions. Comparing
objectives measures the combined effect of these signals. It cannot establish
that a model has removed unmeasured confounding.

## Experiments

The training draw uses 4,096 studies with 160, 320, 640 or 800 context patients
and 32 queries per study. About four fifths use Round 1 covariates, assignment
and prognostic and treatment scores. The remainder are two-group studies with
randomized or confounded treatment. [The generator](../scripts/survival_curve_data.py)
draws a separate event process and observation process. The original study's
realized clinical outcome never becomes a follow-up duration.

The event laws include exponential, Weibull, delayed, waning and reversing
treatment effects. Some studies have no effect. In others, patients share a
nonzero treatment coefficient or have different coefficients. A shared
coefficient can give different absolute time gains. The observation processes
include complete observation to the study horizon, administrative, independent,
arm-dependent and covariate-dependent censoring. An additional training cutoff
falls at days 180, 365, 730, 1,095 or 1,825 with probabilities 5%, 10%, 15%, 10%
and 60%. The simulator's latent truth can depend on information missing from
the observed baseline. That adds irreducible error when scoring patient profiles.

All five heads share initialization, order of minibatches and 12 epochs of
AdamW with cosine learning-rate decay. The final epoch is used. The 50
development studies are for monitoring. Their seeds and the 125 comparison
studies use disjoint portions of the unsealed selection tier.

| Mode | Question |
|---|---|
| `curve` | How well does the entire objective predict both trajectories and RMST differences? |
| `direct` | How well does direct prediction of each restricted mean perform on identical features with the two RMST losses? |
| `curve_rmst` | What does imposing a coherent curve add with only the same two RMST losses? |
| `observed` | What does the rate head learn with only the factual likelihood? The frozen PFN previously saw synthetic oracle supervision. |
| `risk_sets` | What happens if the three PFN inputs are zeroed during fitting and prediction, keeping all other features and losses? |

The main comparison uses matched follow-up through 180, 365, 730 and 1,825
days. It includes the existing mixed checkpoint, unadjusted Kaplan–Meier,
separately fitted cross-validated penalized Cox models and the zero-effect
reference. The mixed checkpoint was trained through 730 days. Its five-year
number is an out-of-range diagnostic. Additional checks use each five-year
cohort twice, with and without truncation at two years. The same people,
event times and censoring draws are retained. A five-year window permits
earlier dropout. The summaries separate studies with at least ten patients
at risk in each arm at year five.

[Controlled studies](../scripts/survival_curve_challenges.py) repeat 24
randomized cohorts of 800 patients. They compare dropout patterns in two
risk groups, reverse a late effect while holding the first two years fixed,
and test early harm followed by late benefit with zero one-year RMST difference.
Within the controlled studies the adjusted comparator is group-specific
Kaplan–Meier. The empirical curves carry the last level forward if the
observed tail ends early.

Report treatment-effect RMSE in days and survival error in percentage points.
Average squared error across patients and studies before taking the square
root. Centering treatment effects within each study tests personalization
separately from the average effect. A centered skill of zero corresponds to
assigning everyone the true study-average benefit. Negative skill means the
estimated deviations made that prediction worse. The intervals on differences
resample paired studies 5,000 times. They describe variability across synthetic
cohorts with a fixed set of fitted weights.

## Run the experiment

Run from the checkout root with the project environment active. Supply a
trusted mixed tabular checkpoint that includes the training prior. The examples
use one GPU at a 12% process memory limit. CPU operation is supported.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B=artifacts/profiling/structural_round_01_20261216/checkpoints/step1000.pt
R=artifacts/curve_reproduction
python -m scripts.prepare_survival_curves --backbone "$B" --out "$R/cache" --device cuda
python -m scripts.pilot_survival_curves --cache "$R/cache" --out "$R/models" --device cuda
python -m scripts.evaluate_survival_curves prepare --backbone "$B" --cache "$R/selection" --device cuda
python -m scripts.evaluate_survival_curves score --backbone "$B" --cache "$R/selection" \
    --models "$R/models" --out "$R/predictions"
python -m scripts.summarize_survival_curves "$R/predictions" --output "$R/summary.json"
python -m pytest -q tests/test_survival_curve_pilot.py tests/test_survival_curve_evaluation.py
```

Encoded studies are resumable in blocks. Training and scoring verify checksums,
including the identity of the frozen PFN. Choose fresh output directories when
changing configurations. The compact head requires its original backbone.

## Predict on separate context and query tables

Use CSV, TSV or Parquet with unique disjoint patient IDs. Supply an explicit
list of pretreatment predictors present in both tables. The default context
labels are `treatment_indicator` (0 or 1), `event_time` (positive elapsed time)
and `event_indicator` (1 for event, 0 for right censoring). Encoding is fit on
the context. The curve pilot does not use the role hints or text pathway.

```bash
python -m scripts.predict_survival_curves --backbone "$B" --checkpoint "$R/models/curve.pt" \
    --context context.csv --queries queries.csv --features age stage \
    --time-unit days --landmark-unit years --landmarks 1 2 3 4 5 --output curves.csv
```

Each row identifies a patient and landmark. Columns include both survival
probabilities, their difference in percentage points, both restricted means,
their difference in days, the two numbers at risk and the follow-up flags.
Only pretreatment information available at the index date belongs in the
feature list. Check treatment overlap and censoring within relevant subgroups
before interpreting a curve.

## Uncertainty for a patient profile

Pass `--ci-resamples 1000 --ci-level 0.95` for approximate pointwise intervals
at each requested time. Both arm survival probabilities, both restricted
means and the two treatment differences get their own intervals. Add
`--ci-simultaneous` for separate bands across the requested supported
times. The [patient interval guide](patient_intervals.md) explains the
column names and how to interpret missing bounds. Repeated sampling of a
context cannot identify survival beyond its follow-up or correct model bias.
