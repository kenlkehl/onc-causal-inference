# Round 7 sealed synthetic design

**Evaluator only until the estimator freeze.** All observations are fictional.
No patient records, external clinical estimates, fitted encoders or candidate
predictions enter these laws. The scenarios define a mathematical experiment.
They do not describe clinical practice or recommend care.

## Before generating the sealed draws

Each of ten fixed laws contributes five draws, indexed 0 through 4. Each draw
has 1,200 context and 300 query patients from the same population of baseline
states. The specification, numeric seed bank and text were fixed before
generating the draws. The first population calculations satisfied the design
requirements without changing any effect, assignment, case mix or noise
parameters. Pre-sampling source cleanup concerned formatting, unused names,
invalid query sizes and the label for the unused intermediate power band.

The population checks require the following.

- Two multimodal nulls, three powered, one weak and two structural stress
  tests, plus one null and one heterogeneous 128-column tabular control.
- Every null has exactly zero unit effect and a naive population contrast
  more than eight oracle standard errors from zero. Both multimodal nulls
  retain more than eight standard errors of bias after exact adjustment
  for all structured measurements.
- The reference signal for each powered study is at least four, and the weak
  study has positive signal at most two. Classification uses the full law
  before any draw. The panel controls are scored separately.
- Observed-chart arm probabilities lie in [0.07, 0.93] except the designated
  treatment restrictions. Each structural study has unsupported mass between
  0.15 and 0.30, both arms affected in different regions and a counterpart
  with identical baseline and potential outcome distributions.

Generator checks require independently decoded chart sufficiency, factual
export and reload after anonymization, reproducible stream separation,
treatment reversal under coupled innovations, arm-specific support and
independent numerical integration of survival oracles. For the notes, check
exact invariance of surface features with clinical values varied at fixed
rendering, then run five-fold surface-only probes for the combined wordless
features and joint word-length and tokenizer-piece features on every
multimodal context. The diagnostic flags are out-of-fold R² above 0.05 for
propensity or nonconstant CATE, or an assertion AUROC outside [0.38, 0.62].
These are leakage diagnostics. No pipeline, treatment model or outcome
model will be fit, and no draw will be replaced.

## Causal targets and observed information

The target population is the law of the observed baseline clinical state
$X$. It contains every relevant manual value, the recorded symptom series
with its presence pattern, two clinical findings at each visit and the
printed values of a clinical measurement at both visits. The tabular controls
use eight observed assays as their sufficient state. Other measurements and
presentation variables are ancillary conditional on $X$. The population
builder enumerates $X$ and integrates the ancillary variables out exactly.
It never estimates moments on the study being generated.

Sampling the chart precedes treatment. Independent random innovations then
generate $A$ from $e(X)$, potential outcomes and, where needed, potential
follow-up. Each intervention specifies one care pathway, outcomes are
individual and there is no interference. Consistency selects the outcome
for the realized arm. A common uniform or common residual can couple the
two potential outcomes. In each null this coupling makes the outcomes
identical patient by patient. For non-null laws the marginal arm laws
suffice for every target, regardless of the coupling.

The arm target is $\mu_a(x)=E[Y(a)\mid X=x]$, where the survival outcome
is $\min(T(a),270)$. The CATE is $\tau(x)=\mu_1(x)-\mu_0(x)$. The ATE
integrates this difference over the population masses. The query ATE
averages the same conditional contrast over that draw's query records.
The evaluator fields named `true_y0_ctx`, `true_y1_ctx` and `true_ite_ctx`
store conditional means and their difference. They contain no unit-level
residuals. The simulator supplies a particular full-law truth even for
unsupported regions. Those values cannot be identified pointwise in the
structural studies under the stated observed-data assumptions.

### Why the text suffices

Each history has two visits, one 31–60 days and one 1–12 days before index.
A visit records two distinct clinical assessments, a numeric measurement
and an ancillary pulse. Up to three incidental sentences are inserted and
the sentence order is randomized. Measurements are printed exactly at their
generating precision. The earlier and later words and numbers, aligned by
visit date, recover every text predictor. The independent decoder in the
generator tests uses clinical terms and separates the pulse from the other
number. It needs neither indices from the sampler nor the causal labels.

**Transport is assumed at the level of clinical meaning.** The two sites
sample identical clinical states. Each concept has four common phrasings
and two additional phrasings per site, all with the same clinical vocabulary
for the findings. The date windows, pulse, templates, order, filler and
note type use randomness independent of the disease state, treatment,
outcome and censoring. Some literal query sentences have zero probability
in the context. Generalization to them relies on semantic equivalence and
on invariance of potential outcome laws to wording. There is no claim
of positivity for every raw string or of unseen-vocabulary transfer. The
shared state and both treatment arms have positive probability in each
identified study. The same semantic mapping works after stripping the
study ID and feature names.

### Eight families, ten laws

| Family | Clinical observations and intervention | Outcome and mechanism |
| --- | --- | --- |
| Dexterity | Keyboard hours, neuropathy grade, hand pain, finger taps, grasp and tremor. Referral to hand therapy versus standard follow-up. | Persistent difficulty with daily tasks, binary. Heavy keyboard use modifies the role of grip in both referral and prognosis. The effect is exactly zero. |
| Repletion | Age, time since discharge, nausea, meal duration, appetite and taste. Dietitian referral versus ordinary review. | Percentage points of weight lost. Assignment log odds and mean response are additive across modalities. Missing earlier nausea is marginalized. The effect is exactly zero. |
| Endurance | Prior training load, travel time, leg fatigue, respiratory rate, exertional dyspnea and edema. Supervised conditioning versus home pacing. | Change in walk distance in meters. Training load and recent dyspnea interact in referral, prognosis and the treatment contrast. Residual variance varies by arm and state. |
| Jaw | Rescue doses, symptom duration, chewing pain, jaw opening, swelling and cold sensitivity. Preventive oral care versus routine scheduling. | Pain flare, binary. New swelling and declining jaw opening influence triage. The smooth risk difference is deliberately weak. |
| Transfers | Weekly home assistance, prior admissions, transfer difficulty, timed mobility, gait and fear of falling. Home versus clinic rehabilitation. | Readmission, binary. Assistance modifies the effect of impaired gait. Two access policies have identical potential outcomes and covariates. |
| Swallow | Referral network, past radiation dose, oral pain, sip volume, swallow screen and cough. Supervised swallowing rehabilitation versus routine coaching. | Days free of feeding escalation up to day 270. Early and late hazards differ. Two network follow-up policies share one event law. |
| Burden | An ordinal panel informs assignment to a monitoring call versus an ordinary reminder. | Follow-up symptom burden, continuous. Threshold and joint assay abnormalities confound a true null. |
| Pattern | A second ordinal panel law informs assignment to in-person versus remote review. | Unplanned admission, binary. Opposing assay patterns modify treatment response. |

The six multimodal families each have two active manual measurements among
six fields. They have distinct distributions of serial findings and distinct
clinical mechanisms. The controls contain 128 ordinal assay values in 16
correlated groups. Eight components have direct roles. The remaining 120
can carry proxy information, but their random innovations do not enter
treatment or outcomes. Both panels and both support pairs use independent
draw streams. A pair is one family for interpretation. Five draws per law
can expose failure modes and cannot establish frequentist coverage.

For example, let $g$ denote prior load coded from $-1$ to $1$ and $q$
denote recent severe breathlessness coded $-1$ or $1$. Endurance includes
$1.25gq$ in the log odds of the referral component before mixing with
random assignment, $-12gq$ in the untreated mean and $-29gq$ in the
contrast. The audit checks the four-cell difference holding every other
observed measurement fixed, and checks the corresponding zero interaction
in the additive comparison. Dexterity uses a separate null interaction,
including $1.23gq$ in referral and $0.8gq$ in prognostic log odds with
$g$ now keyboard use and $q$ grip status.

### Missing earlier history

In Repletion, let $G$ be coded age, $B$ time since discharge, $V$ recent
nausea and $U$ earlier nausea. These are rescaled to $-1,0,1$. Conditional
on the other fields, the distribution of $U$ is proportional to
$\exp[(0.9V-0.3B)U-0.42U^2]$. The probability of omitting the earlier
score is $\operatorname{expit}(-0.55+0.6B-0.5V+0.25G)$. Missingness
depends only on observed fields, with positive probability of recording
every earlier score. Omission removes the actual measurement from the
series. No missing sentinel is sent to a worker.

Treatment uses the present score, the missingness indicator and the
earlier score only when recorded. The outcome still depends on the
underlying $U$ through a term $0.92U$. Thus the omitted value is genuinely
prognostic. Given $X$, assignment is independent of the missing score and
of the outcome innovation, so $A$ is independent of both potential outcomes.
Missing at random alone would not give this result if assignment used the
hidden score. Recorded histories identify the mixture weights at every
other-field configuration. The arm means average the component means under
those weights. The conditional variances add the between-component variance
to the noise variance. For recorded histories the weights are point masses.
The factual sampler draws the component and a residual separately.

## Population oracles

The script uses exact state probabilities, without truncating propensities
or estimating a reference sample. Write $v_a$ for the arm-specific conditional
variance in an uncensored study or the censoring-adjusted innovation variance
below. For an identified ATE, the nonparametric observed-data efficiency
variance per observation is

$$
V=E[v_1/e+v_0/(1-e)+(\tau-E\tau)^2].
$$

The oracle standard error is $\sqrt{V/n}$. The treatment overlap diagnostic
is $\kappa=E[1/(4e(1-e))]$ and its effective sample size is $n/\kappa$.
Continuous outcome scale is the standard deviation of a potential response
under independent equal randomization, including both between-arm and
between-state variation. Binary scale is one and restricted-time scale is
the horizon in days.

The power classification uses a one-dimensional Robinson score in a **known**
direction. With $w=e(1-e)$ and $d=\tau-E[w\tau]/E[w]$, the reference value is

$$
z=\frac{\sqrt n\,E[wd^2]}
{\sqrt{E[wd^2((1-e)v_1+ev_0)]}}.
$$

For exact nulls set $z=0$. This describes signal relative to residual noise
when the direction is supplied. Discovering a useful direction from the
context can be substantially harder. A large value is no guarantee of
learned CATE performance.

### Restricted mean survival time

The five event intervals have endpoints 0, 28, 84, 140, 210 and 270 days.
On each interval of width $D$, the event process has a constant rate with
integrated hazard $h$ and conditional survival $s=\exp(-h)$. Follow-up can
stop at the left boundary with probability $d_j$ conditional on still
being followed, with $d_0=0$. Given the observed chart and arm, event and
censoring innovations are independent. Those remaining without an event
at day 270 are administratively censored there, with known restricted time.
The observed-time weight uses $P(C\ge t)$, so censoring exactly at $t$
does not remove the subject from that risk set.

The first two raw moments of waiting time capped at $D$ are
$m_1=D(1-s)/h$ and $m_2=2D^2(1-s-hs)/h^2$. Let $M'$ be the next interval's
mean remaining time given survival. Starting with zero remaining time at the
horizon, the current mean is $M=m_1+sM'$. The variance revealed by observing
the current interval is $I=m_2+s(2DM'+M'^2)-M^2$. The full conditional
variance satisfies $W=I+sW'$. For the observed-data efficiency variance
the recursion is $v=I/G_j+sv'$, where $G_j$ multiplies all retention
probabilities through the interval's left boundary. This follows from
the orthogonal innovations in conditional mean as the event history is
observed. The continuation mean is conditioned on survival. Observing an
innovation requires retention and inverse weighting inflates its variance
by $1/G_j$. The code leaves this term undefined for an unsupported arm.
The `sigma0_sq_q` and `sigma1_sq_q` fields always contain full conditional
restricted-time variance, before censoring adjustment.

### Structural comparisons

Both structural difficulties are deliberately **moderate**. One measured
category identifies the regions in each pair. These comparisons do not
demonstrate detection of arbitrary holes in joint text and continuous
measurement support. The paired laws have different draw streams. Only
the population mechanisms are matched.

- In Transfers, home care is unavailable at zero hours of assistance and
  clinic care is unavailable at twelve hours. At those two extremes the
  overlap comparison gives home probabilities 0.18 and 0.82. The interior
  is identical. The structural law loses arm 0 for 10.71% and arm 1 for
  11.10% of the target population. Any missing binary risk can independently
  vary over [0, 1] without changing the factual law. This gives a population
  ATE interval of [−0.11533, 0.10279].
- In Swallow, follow-up ends after day 84 for arm 0 in network 1 and after
  day 140 for arm 1 in network 2. The comparison replaces each certain
  dropout with probability 0.29. Every other censoring probability, every
  event hazard and treatment assignment agree. For a last observable time
  $K$, the lower mean is $E[\min(T,K)]$ and the upper adds
  $(270-K)P(T>K)$. These are sharp limits under unrestricted event tails,
  allowing events arbitrarily close to the cutoff from above or survival
  to the horizon. They require no extrapolation of exponential hazards.
  The lost support masses are 12.98% for arm 0 and 11.98% for arm 1.
  The compatible population ATEs range from −11.58890 to 15.34432 days.

The contrast lower endpoint subtracts the upper control mean from the lower
treated mean, with the reverse operation for the upper endpoint. Exact state
masses give `manski_ate_bounds`. Averaging over the realized query gives
`manski_query_bounds`. Each study exposes the unsupported arm and patient
masks to the evaluator. Neither partial law has a regular point-ATE standard
error. Its two efficiency fields are NaN and its reference signal is null.
A structural treatment zero produces infinite $\kappa$ and zero treatment
ESS. The follow-up restriction still has a finite treatment ESS. These
nonfinite values are deliberate diagnostics and must be represented as
unavailable when exporting strict JSON.

## Population calibration

The table reports rounded exact population quantities. Bias is the naive
difference in arm means minus the population ATE. In survival studies it
refers to the full restricted outcome, before censoring. The standardized
bias after structured-only adjustment uses exact observed-stratum means
within treatment arms, weighted by population stratum probabilities. This
adjustment includes history availability. Ancillary measurements do not
change the result. Dashes mark undefined or inapplicable entries.

| Law | States | ATE | CATE SD | Oracle SE | Oracle z | Naive bias | Structured-only bias in SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dexterity | 20,736 | 0 | 0 | 0.0251 | 0 | 0.3057 | 10.34 |
| Repletion | 27,648 | 0 | 0 | 0.0996 | 0 | 1.5220 | 12.71 |
| Endurance | 20,736 | 8.9744 | 32.1509 | 2.4769 | 13.18 | −35.8924 | −13.24 |
| Jaw | 20,736 | −0.0088 | 0.0272 | 0.0280 | 0.96 | 0.1352 | 3.24 |
| Transfers, shared | 34,560 | −0.0105 | 0.2396 | 0.0288 | 8.23 | 0.0672 | 1.43 |
| Transfers, policy | 34,560 | −0.0105 | 0.2396 | — | — | 0.0690 | — |
| Swallow, extended | 27,648 | 0.9777 | 70.7169 | 6.0341 | 12.98 | −18.5011 | −2.22 |
| Swallow, limited | 27,648 | 0.9777 | 70.7169 | — | — | −18.5011 | — |
| Burden | 6,561 | 0 | 0 | 0.4236 | 0 | 4.0404 | — |
| Pattern | 6,561 | −0.0388 | 0.2714 | 0.0286 | 10.20 | 0.0751 | — |

The three null naive biases are 12.17, 15.28 and 9.54 oracle SEs respectively.
The missing-score mass in Repletion is 37.77%. All identified propensities
lie between 0.0737 and 0.9138. The minimum probability of continued follow-up
to the horizon in the extended study is 0.4974.

## Validation and replay

### Procedural separation

A fresh fixed 128-bit seed, law index, draw index and channel number
initialize each NumPy generator. Separate channels generate the context
and query states, assignment, outcome innovations, censoring or missing-score
innovations, the two manual panels and the two sets of notes. No clinical
value changes the selected templates or number of random choices. The
draw ID is an opaque digest in the evaluator. Workers receive a constant
study identifier and generic column names. There are no query labels,
regime fields or patient IDs in a worker input. The benchmark uses no
calibration cohort from the sealed bank. All fifty original draws were
retained. No parameter, seed, law, template or draw was selected in
response to realized study values or model performance.

The only regressions or classifiers in this audit are the pre-existing
wordless leakage diagnostics. They use oracle labels for diagnostics only.
They do not fit factual treatment or outcome labels, run a candidate model,
use encoder weights or read predictions. Tokenizer validation reads the
frozen local tokenizer's piece counts without supplying token identities
to any probe. No clinical reference data were read.

### Checks and observations

- **Blinded transport.** Each study was validated, stripped, exported and
  loaded through `scripts.swarm.round4_factual`. The audit checks exact
  nested schema keys, anonymous fields, absence of law names, real numeric
  arrays, pre-index dates and both survival aliases on the serialized input
  before reconstruction. It compares the resulting input digest and
  reconstructs the observed sufficient state for both roles using the
  factual fields. Conditional means, arm probabilities, contrasts,
  variances, support masks and bounds agree with the enumerated states.
  All 50 IDs, anonymous digests, assignments and manual query arrays
  were distinct. Context treatment shares range from 43.17% to 52.50%.
- **Reversal and independence.** Reversing arm-indexed quantities and
  reflecting the uniform used for treatment reverses every assignment and
  contrast while preserving the other factual fields, including censored
  outcomes. Replaying a draw with a single query preserves its first query
  and full context. Replacing the assignment and outcome innovations in
  each law leaves all pre-index data unchanged.
- **Missing values.** The audit recovers the arm-specific means and variances
  for each missing-history state by mixing the corresponding recorded
  histories. A separate simulation checks the mean and variance of the
  standardized residual on 100,000 missing-history examples.
- **Time to event.** Forward 16-node Gauss–Legendre integration per interval
  checks both survival laws across every enumerated state and arm. The
  audit derives the observed-data variance from decreases in the surviving
  conditional variance mass, independently of the backward recursion.
  Maximum absolute differences are below $1.2\times10^{-13}$ days for
  means or compatible endpoints and $2.4\times10^{-10}$ days squared for
  finite variances. The numerical check centers times at day 270 so the
  final atom contributes exactly zero centered moments. A separate 100,000
  example simulation checks inverse-weighted observation, first moments and
  second moments by arm. The fraction censored before the horizon across
  the ten sealed survival cohorts ranges from 13.25% to 20.42%.
- **Wordless leakage.** The 120,000 pre-index notes contain four to seven
  sentences each, including one clinical quantity and an incidental pulse.
  The test verifies each paired phrase and every allowed number with
  character, punctuation and token-piece counts. It also varies all 256
  combinations of the two clinical numbers and four findings for a fixed
  rendering at each site and in each family. All five content-free and
  four tokenizer surface feature families are invariant under these swaps.
  These checks include digit-bearing sentences separately because the
  original frozen probes omit them. They verify the presence of numeric
  information without running a candidate's numeric encoder.

The five-fold empirical controls below cover all 40 multimodal contexts.
The six binary labels per context consist of four findings and the two
clinical numbers split above their respective context means. An AUROC
range is over all 240 fitted label diagnostics for a feature family.
The CATE check omits exact nulls. Negative $R^2$ means the diagnostic
predictions scored below the constant oracle-mean benchmark. These are
checks of particular features and probes. They cannot rule out every
conceivable shortcut.

| Probe | Assertion AUROC range | Highest propensity R² | Highest CATE R² |
| --- | ---: | ---: | ---: |
| Combined wordless features | 0.4278–0.5618 | −0.0153 | −0.0223 |
| Word length and piece count | 0.4279–0.5615 | −0.0138 | −0.0199 |

### Reproduction

With the project environment and frozen tokenizer available, run the
generator-only tests from the repository root. The tokenizer checks skip
when their dependency is unavailable. The validation reported here used
the frozen tokenizer.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -p no:cacheprovider tests/test_adversarial_healthcare_r7_dgps.py
```

`get_adversarial_healthcare_r7_sealed_eval_laws()` defines the order below.
The anonymous input aggregate is SHA-256 over the concatenated 32-byte
values of the stripped input digests in that order, with draw indices
0 through 4 nested inside each law. It is an input reproducibility check
for the validation environment. The manifest binds the generator source,
including seed bank and roster, benchmark dependencies and the expected
tokenizer digest.

| Object | SHA-256 |
| --- | --- |
| Generator source | `d6e54ee9d04d7adbf0ee008e645f21843c79319eca280941e3ca37eb8a3f8559` |
| Sealed manifest | `6f4d18da4de3129fe0349d0b844c3fe273dc08a296c1c45cb72356dff18321c8` |
| Frozen tokenizer | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` |
| Anonymous input aggregate | `54116b6aff8d76e804175083f1b81a7e87f69e472641ebf3c2066943727ab7b5` |
