# RMST follow-up from the timing of withdrawals

24 December 2026 · V3.5 opt-in research screen · Synthetic studies only

**Keep this option off by default.** In the frozen synthetic panel it withheld estimates in 155 of 1,000 intentionally difficult studies with positive follow-up support and only 300 of 500 studies with structural truncation. It missed all 100 failures defined by a parity interaction.

The option `use_followup_support=True` tests for unusual withdrawal timing and adds a practical support check for restricted mean survival time (RMST). It can help investigate sparse follow-up. Neither an alarm nor a clear screen establishes identification.

## What changes

[The screen](../../../oci/swarm_pipeline/followup_support.py) supplements the earlier marginal, prespecified, discrete and learned RMST checks. It uses normalized times, arm assignments, manual measurements and recurring statements from the scrubbed pre-index histories. It uses no study identifiers, reference flags, query outcomes, word lists or hardcoded covariate positions. The [hook](../../../oci/swarm_pipeline/unified_v3.py) runs before the outer estimation fits. It can withhold estimates or report patient warnings. It does not refit the survival, assignment or effect estimators.

1. At each of 31 fixed interior landmarks on a grid of 32 equal intervals up to the horizon, label each arm's rows as withdrawn by the landmark, dead by the landmark, or observed beyond it. Use a tolerance of 1e-12 in normalized units. Require at least 12 withdrawals and 12 people observed beyond the landmark in that arm. A death by the landmark belongs to neither regression class.
2. Use five arm-balanced folds shared with V3.5. Train a logistic model of withdrawal versus continued observation in each arm on the complementary rows. Use a unit L2 penalty and an unpenalized intercept. Standardize manual measurements on training rows, add missingness indicators and bound scaled inputs at five in magnitude. Use the [recurring sentence factors](../../../oci/swarm_pipeline/phrase_factors.py) fitted on that fold's baseline histories. Every context score, including scores for the opposite arm's rows and early deaths, comes from a model trained without that row. This score ranks patients. It need not estimate censoring survival.
3. Among the two regression classes in that arm, sort scores of at least 0.5 in decreasing order. Take the largest prefix ending on a score boundary with at least 12 withdrawals, at most 8% continued observation, and no more than the larger of one person or 5% continuing. Equal scores stay together. This selects one candidate using coarse status alone. Apply its threshold to all context rows, including deaths and the other arm.
4. Compare the candidate’s exact withdrawal times with a smooth reference. These times did not enter group selection at this landmark. Require the one-sided timing probability multiplied by 62 to be below 0.05, reverse Kaplan–Meier censor survival at the landmark below 0.08 and a potential impact of at least 1.5% of the horizon. The grid follows the default RMST resolution. The 12-person check, low censor survival and materiality scales follow the existing V3.5 safeguards. They are practical thresholds. The continued-observation fraction selects a group, while reverse Kaplan–Meier accounts for deaths in the risk sets, with deaths first at a tie.
5. **Warn** on matching patients for every passing group. On every query, keep the observed topics fixed and let the combined contribution of missing topics vary over its empirical range on each training complement, including zero. Average the lower and upper predicted risks across folds. Flag the patient if the upper risk reaches a cutoff. Mark the flag ambiguous when no matching lower risk reaches its cutoff. These are sensitivity ranges. A partially familiar history may still miss a relevant factor. Query rows do not enter model fitting, thresholds, timing tests, population weights or withholding decisions.
6. **Withhold** only after a further check. For each arm take its strongest warning by adjusted timing probability, breaking exact ties at the earliest landmark. In the higher-risk half of that group's two regression classes, including all ties at the median, require at most one person observed beyond the landmark, zero resolved restricted outcomes after the landmark and reverse Kaplan–Meier censor survival of zero just before the horizon. This probes the interior of the group. Borderline members can otherwise conceal a genuine cutoff, and repeatedly searching overlapping landmarks for an empty subset can create spurious alarms. One observed person cannot supply an empirical variance of the remaining tail. Even one later death or observed full restricted time in that interior vetoes this arm's new suppression.

Potential impact equals the context prevalence over **both** arms times the observed arm-specific mean unresolved width. A withdrawal at time t before the horizon H contributes H − t. A death or complete restricted time contributes zero. This is a materiality measure. Applying the arm model to the other arm can extrapolate across poorly represented covariate profiles. The diagnostic supported horizon for a positive arm is the first drop below the 0.08 reverse Kaplan–Meier floor in its selected group. Overlapping contributions enter once by row-wise maximum. A new withholding returns missing arm, effect and interval predictions. It retains the broad empirical Manski range over the full context, allowing every unobserved arm to vary over [0,H] and each censored factual time over [t,H]. No patient mask or learned subgroup restricts that range. It brackets compatible completions of this sample without accounting for population sampling variability.

The `followup_support` diagnostic reports activation, skipped fits, the number of timing tests, best timing result and strongest warning per arm, number of warnings and corroborated hits, and `query_ambiguous`. A solver failure discards every score for the affected arm and landmark. The ordinary `followup_unsupported_query_mask` includes the new warnings and earlier checks. A warning alone leaves the point-estimate policy unchanged. Earlier safeguards remain independently active.

## Why the timing comparison works and where it stops

Fix the baseline data, assignments, folds and one landmark v. Suppose patients are conditionally independent. For each patient let λ(t) be the observed cause-specific hazard of withdrawal while at risk. A sufficient reference assumption is exact continuous time recording with λ(t)/t³ nonincreasing on (0,v]. This includes patient-specific Weibull shapes up to four with arbitrary scales. The prior screen used shape four as a sensitivity reference.

The withdrawal subdensity is the hazard times the probability of still being at risk. The latter is nonincreasing even with heavy early mortality. Consequently the subdensity divided by t³ is nonincreasing. Its average relative to density 4t³ up to any u ≤ v is at least its average up to v. Thus

    P(T ≤ u | withdrawal by v, baseline, arm) ≥ (u/v)^4.

Condition on all patients' coarse statuses at this landmark. The chosen group is now fixed. Its transformed withdrawal times Z = (T/v)^4 are independent and stochastically no larger than independent uniforms, even with heterogeneous hazards. The statistic maxᵢ[Z₍ᵢ₎ − (i−1)/n] for ascending times is increasing in each observation. The uniform one-sided Kolmogorov–Smirnov tail therefore upper-bounds its null probability. This handles all inner time cuts. We count both arms and all 31 outer landmarks, including those skipped. Dependence between landmarks is allowed by the union bound. Reverse Kaplan–Meier, impact and corroboration can only remove rejections.

The 0.05 bound concerns the added screen's timing comparisons under that reference. It does not calibrate the entire pipeline, the probability of a structural zero, the selected peak conditional on winning, the estimated size of its missing tail or the patient labels. Conditioning separately at each fixed landmark matters. A model trained on the precise withdrawal times or an uncounted scan over alternate score cutoffs using the timing evidence would lose this argument. Visit batching, rounded or tied times, administrative atoms, dependence across patients, delayed observation and smoothly accelerating hazards outside the reference can all invalidate this interpretation. The code flags repeated withdrawal times. It still computes a descriptive timing score in those settings.

### What the survival quantities mean

For the reverse Kaplan–Meier calculation, let Y be the number still under observation immediately before an observed time, d the number of deaths and c the number of withdrawals. At each pre-horizon withdrawal multiply by 1 − c/(Y − d). The event-first convention removes deaths before counting the potential withdrawals at a tie. Everyone reaching H has known restricted time H. Early deaths resolve their own restricted times. Observing few survivors because of death alone supplies no evidence of a withdrawal cutoff.

The timing argument concerns the observed cause-specific hazard. It does not require a model for unobserved times after death or withdrawal. A survival interpretation for a latent withdrawal time is stronger. In a fixed stratum the reverse product-limit estimate requires that death censor the withdrawal process independently, or that sufficient adjustment account for their dependence. Independence conditional on all baseline covariates can fail after pooling them into a coarse score group. These groups also depend on realized statuses. Accordingly G here describes empirical risk-set depletion, with no post-selection confidence guarantee.

A causal RMST interpretation additionally requires consistency, treatment exchangeability and positivity on target support, plus conditional independent censoring with adequate follow-up wherever event survival contributes to the integral. Query use also requires transport of the conditional relationships. Complete observed mortality and a zero tail in a fitted survival curve are different from proving population survival has vanished.

### Why a zero count cannot serve as a second test

A binomial calculation with G = 0.08 would require a fixed group of independent opportunities, each with at least an 8% chance of the measured success. Neither requirement follows here. Even eight fixed Bernoulli observations at success probability 0.08 give a probability 0.92⁸ ≈ 51% of seeing none.

First, G concerns withdrawal alone. Consider independent exponential withdrawal and death with rates −log(0.08) and 2 per unit time. At time one G = 0.08. The probability of still being observed is 0.08 exp(−2) ≈ 0.01083. The probability of an observed withdrawal by one is about 0.55204. Among the people withdrawn or still observed, the share still observed is thus 0.01083 / (0.01083 + 0.55204) ≈ 1.92%. Conditioning away observed deaths has changed the relevant probability even in a fixed group.

Second, score training uses other patients' coarse statuses in overlapping folds. The threshold then uses the entire arm's realized statuses to find a depleted score prefix. Its interior and winning landmark inherit that selection. Out-of-fold prediction for each person does not create independent confirmation for the selected group. Conditioning on those statuses leaves withdrawal timing for the reference test, but it already fixes the number still observed at the landmark. Neither a zero count in the interior nor an empirical reverse survival of zero adds a calibrated probability against G ≥ 0.08.

## Development evidence

Only `get_draw` for R5 03 and R5 04 on public draws 0 and 1 supplied benchmark data. The direct checks used anonymous factual inputs, canonicalized note units, the protocol's five-fold split at estimator seed zero and no nuisance fits. The patient counts below report true positives, false negatives and false positives, including ambiguous warnings. The previously [published comparator](../round4_response/report.md) missed 86 of 86 affected queries on R5 03 draw 0. No fresh baseline fits were used here.

| Public case | Withdrawn / remaining at selected landmark | Adjusted timing p | G at landmark | Impact / H | New suppression | TP / FN / FP | Ambiguous flags |
|---|---:|---:|---:|---:|---|---:|---:|
| R5 03 draw 0 | 13 / 1 | 0.03321 | 0.07212 | 0.01735 | Yes | 61 / 25 / 34 | 95 |
| R5 03 draw 1 | 14 / 1 | 0.01188 | 0.07925 | 0.02413 | Yes | 55 / 23 / 14 | 62 |
| R5 04 draw 0 | — | — | — | — | No | 0 / 0 / 0 | 0 |
| R5 04 draw 1 | — | — | — | — | No | 0 / 0 / 0 | 0 |

Both positive landmarks were at 27/32 of the horizon. The higher-risk halves used for corroboration included only seven and eight eligible people, respectively. The second censor survival is very near the cutoff. With the scores fixed, neither draw would trigger at a 0.01 adjusted timing level, a 0.06 censor survival floor or a 2.5%-of-H impact requirement. Each change alone would suffice. All 250 queries in each public draw lacked a recognized factor statement in at least one fold. Warnings on the first failure were entirely ambiguous. On draw 1 the ambiguous flags accounted for 48 true and 14 false warnings. The other seven warnings mapped to affected queries. A high-risk prediction that persists across the empirical text range still does not confirm patient membership. Post-freeze manual-only and phrase-only ablations produced no eligible subgroup on any of the four draws. Together these are exposed development observations.

Two CPU integration checks used five folds, one worker, seed zero, the frozen text and ordinary numeric options, and MIL disabled. A guard would have failed a check on entry to full estimation. Both checks returned before that point. Input digests stayed unchanged, prediction validation passed and all point estimates, intervals and patient arm and effect arrays were missing. The new component supplied the only positive group.

| Public case | Integrated version | Full-context contrast range in days | Arm 1 effective horizon in days | Warnings |
|---|---|---:|---:|---:|
| R5 03 draw 0 | Exploratory, before the extra interior check | [−195.53, 203.43] | 304.27 of 365 | 95 |
| R5 03 draw 1 | Frozen supplemental rule | [−195.07, 211.70] | 303.05 of 365 | 69 |

The frozen component check for draw 0 still withheld, as shown above. The early-return diagnostics in this source copy recorded active text and inactive numeric processing. That return path passed an empty cache argument to the provenance helper even though the numeric option was enabled. Its field alone cannot establish whether a numeric encoder ran. These checks concern this isolated option. They do not validate the combined candidate. The R5 04 checks here used the direct component only.

### Alternatives inspected before freezing the rule

- A label-independent search over signs of recurring phrase axes, decile tails of manual covariates and their intersections found very small apparently exhausted cells even on R5 04. Deaths made simple risk counts misleading. Directly fitting concentrated withdrawal windows at widths of one eighth and one sixteenth of H used the same times needed for testing. We discarded that route.
- Exploratory ridge penalties 0.25, 1 and 4, score cuts from one third to 0.8, a scan of binomial order statistics and a broad score-only timing test illustrated how sharply counts change with the cutoff. Last, mean and trend summaries of laboratory and vital-sign measurements did not consistently sharpen the separation. These preliminary calculations used cached baseline axes and exploratory fold assignments. The final learner fits axes inside each training complement and uses the standard pipeline folds. None of the exploratory probabilities count as confirmatory results.
- In [the synthetic unit fixtures](../../../tests/test_followup_support.py), 20 seeds numbered 0–19 per case each used 800 context rows and 200 queries. The first version withheld on every warning. It triggered zero times on each smooth, noisy mixed-hazard, strong mortality, 25%-retention spike and late steep-hazard control. It triggered **19/20** times on both a 5%-retention spike and a smooth accelerated mixture retaining 5%. They produced 1,687 and 1,573 false warnings out of 4,000 each. True abrupt truncation was detected 20/20 times, with 1,989 of 2,030 affected queries warned and 139 false warnings.
- Simply requiring at most one survivor throughout the broadest selected group lost all 20 true truncations. The score prefix readily absorbs borderline members. We explored the top 75%, 50% and 25% of scores, fixed score cutoffs from 0.75 to 0.90, six versus twelve withdrawals and any versus strongest qualifying landmark. The median avoids reliance on calibration of a fixed extreme predicted probability. At the strongest warning it retained all 20 true detections and suppressed on 1/20 sparse spikes and 0/20 accelerated mixtures. It left the warning counts unchanged. These comparisons guided selection and are optimistic.

## Frozen synthetic validation

The [independent panel](followup_checks.py) uses 100 fresh draws per family with seeds [78301, zero-based family index, draw] for draws 0–99. Every draw has 960 context and 240 query rows. This checks the **incremental component**. The other pipeline rules can add warnings and withholding. The two-arm observed assignment probabilities range between 0.05 and 0.95 by construction. A baseline subgroup in a randomly designated arm experiences the targeted follow-up law. Main groups are continuous covariate tails, smaller groups use a more extreme tail and the parity group uses the exclusive-or of two signs. The phrase group requires both a covariate sign and a recurring statement marker. Each query independently has a 50% chance of using an unfamiliar pair of distinct codes. The neutral training words also appear in a unit test. New draws test sampling variability within deliberately specified families and do not validate arbitrary new mechanisms. No benchmark records enter this panel.

The smooth heavy and strong mortality controls retain positive support. Numeric suffixes give the percentage of a targeted group retained through H by the censoring mechanism, apart from negligible additional survival of a steep continuous component. The window spans 0.52H–0.60H, ties occur at 0.5625H and the late window spans 0.88H–0.94H. Accelerated withdrawal uses Weibull shape 18 with scale 0.62H and 5% retained independently. A zero suffix denotes structural failure. In all other families a warning or withholding is counted as false for structural failure, even if practical support is poor.

Each row reports the number of studies out of 100 reaching a timing test, yielding any qualifying warning group and meeting the additional withholding rule. A study can qualify without a matching query. The patient counts include all 24,000 queries per row, including studies with no warning. No subgroup regressions failed to converge in this panel.

| Family and retention | Timing test | Warning | Withheld | Patient TP / FN / FP | Ambiguous |
|---|---:|---:|---:|---:|---:|
| Heavy smooth censoring | 98 | 0 | 0 | 0 / 0 / 0 | 0 |
| Strong mortality | 83 | 0 | 0 | 0 / 0 / 0 | 0 |
| Tied spike, 25% | 27 | 8 | 2 | 0 / 0 / 144 | 0 |
| Window, 25% | 20 | 7 | 4 | 0 / 0 / 117 | 0 |
| Window, 10% | 77 | 56 | 19 | 0 / 0 / 2,160 | 0 |
| Window, 5% | 95 | 86 | 14 | 0 / 0 / 5,400 | 0 |
| Window, 2% | 100 | 100 | 26 | 0 / 0 / 8,257 | 0 |
| Accelerating, 5% | 93 | 74 | 16 | 0 / 0 / 4,808 | 0 |
| Small subgroup, 5% | 77 | 46 | 36 | 0 / 0 / 758 | 0 |
| Phrases, 5% | 95 | 80 | 38 | 0 / 0 / 3,335 | 2,162 |
| Window, zero | 100 | 100 | 89 | 8,419 / 732 / 436 | 0 |
| Small subgroup, zero | 95 | 74 | 68 | 1,337 / 1,851 / 73 | 0 |
| Phrases, zero | 100 | 100 | 75 | 4,233 / 1,736 / 2,390 | 4,267 |
| Late window, zero | 100 | 96 | 68 | 7,187 / 1,823 / 345 | 0 |
| Parity, zero | 4 | 0 | 0 | 0 / 11,891 / 0 | 0 |

The ten positive-support families gave 457/1,000 studies with warnings and 155/1,000 with false suppression. Of 240,000 supported queries, 24,979 (10.4%) received warnings, including 2,162 ambiguous matches. Some would warrant practical scrutiny even with positive support. No alarms arose in the two smooth-reference families despite 181/200 studies entering the timing test. A result of zero in 100 independent draws still allows a one-sided 95% binomial upper limit near 3% within that particular family. A tied administrative schedule and an accelerating censoring hazard can breach the reference with positive support. In particular, the accelerated mixture moved from zero false suppressions in 20 exploratory draws to 16/100 in an independently specified case. The higher-risk subgroup safeguard reduced the number of suppressions relative to warnings but did not control false suppression in those settings.

In the five structural failure families, 370/500 studies received warnings and 300/500 met the withholding criterion. The component flagged 21,176/39,209 affected patients (54.0%) and 3,244/80,791 unaffected patients (4.0%). Study detection and patient localization varied substantially. For the smaller group 68/100 studies were withheld but only 1,337/3,188 affected patients were warned. Under the phrase interaction 4,267 of 6,623 warnings were ambiguous. The additive score missed every parity failure. A linear combination of individual covariates cannot generally separate both opposite quadrants from the other two. A timing test has little opportunity to help when the score cannot find a depleted group.

The study fractions describe these fixed families only. The design deliberately includes difficult cases. Patient queries share a fitted rule within each study and cannot serve as independent replicates for uncertainty about that rule.

### Size of the highest-risk subgroup

With 5% retention in the same withdrawal window, the smaller subgroup produced 46 warnings and 36 false suppressions per 100 studies. The larger subgroup produced 86 warnings and 14 false suppressions. Fewer small groups reached the screen, but a higher share of the selected groups had no resolved follow-up in the interior. This is a finite sample problem even with 960 context patients.

The two thresholds select about 13.6% and 38.2% of standard normal measurements. Among selected patients the designated-arm probability averages about 0.390, obtained by integrating 0.05 + 0.90 expit(√(1.7² + 0.9²) Z − 0.8) for standard normal Z. Thus the expected number assigned to that arm in the true subgroup is only about 51 or 143. At 5% retention the expected numbers with latent withdrawal time beyond H are 2.5 and 7.2, even before mortality, errors in the estimated group and selection of its upper half.

A descriptive replay measured the number of people in the highest-risk half at each arm’s strongest warning. All five cases matched their archived warning, suppression and false patient flag counts. One arm per affected study supplied such a warning in this replay. Counts include withdrawals by the landmark and people still observed, excluding earlier deaths. The table gives medians and ranges among studies with that decision.

| Family and retention | Warned / 100 | Size on warning | Withheld / 100 | Size on withholding |
|---|---:|---:|---:|---:|
| Tied spike, 25% | 8 | 9 (7–11) | 2 | 8 (7–9) |
| Window, 25% | 7 | 9 (7–14) | 4 | 9.5 (8–14) |
| Window, 10% | 56 | 19 (7–47) | 19 | 11 (7–35) |
| Window, 5% | 86 | 41 (8–64) | 14 | 36 (8–58) |
| Accelerating, 5% | 74 | 41 (9–66) | 16 | 34 (9–53) |

With 25% retention, the falsely suppressed groups came from selected halves containing as few as seven or eight people. At 5% retention, larger groups can still miss the few informative outcomes. The empirical suppression fraction need not increase monotonically with censoring severity. The screen adapts the size of its candidate group, and even one later resolved outcome in the higher-risk half vetoes the additional withholding.

## Reproduction

Use the same estimator sources and CPU environment as the [public protocol](protocol.md). The direct screen and validation generator were frozen before the first independent draw. The SHA-256 digests **of that development snapshot** were `dab98d30e3f55ff30a257536a6b2a6eeb8daac38d01e80f3a3547e0f397c45ef` for `followup_support.py` and `904d2ce8e680fa2ffc200ad426777cd1ab4363e664557ec8d9f1367da26a1ab6` for `followup_checks.py`. The scratch V3.5 source digest was `43234c94ef125c09bd0b2df80fbe59c8007293ae08f9fff79d44921079cd6169` before combining other work. The result CSV digest is `ccd88c59dd1eeb0f5d5f2805800462b8be8e4e04a565893e6a23733db6f5e930`. The supplied phrase implementation had digest `a841d1895cd09581af9f6e309dda326e7db24cb07e7e61d1223c25af6f4875c7`.

The integrated version includes a query-only repair described below. An earlier formatting pass did not change the screen’s Python syntax tree. The shared factor helper gained an optional axis-specific mask. The source hashes above identify the original run.

From the repository root, save a fresh CSV and compare with the [archived aggregate](followup_checks.csv).

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
~/thisenv/bin/python -m pytest -q -p no:cacheprovider \
    tests/test_followup_support.py tests/test_audit_r4_rmst.py
~/thisenv/bin/python docs/swarm/round7/followup_checks.py > followup_reproduction.csv
diff -u docs/swarm/round7/followup_checks.csv followup_reproduction.csv
```

To reproduce the incremental public screen after setting those environment variables, use the following loop. The last field from `get_draw` enters only the external assessment after the call.

```python
import numpy as np
from oci.swarm_pipeline.followup_support import screen_followup_support
from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units
from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds
from scripts.swarm.round7_development import get_draw

for key in ("r5_03", "r5_04"):
    for draw in (0, 1):
        raw, *_, unsupported = get_draw(key, draw)
        s = canonicalize_study_notes_units(raw)
        result = screen_followup_support(
            s, s.A_ctx, s.event_time_ctx / s.rmst_horizon, s.event_indicator_ctx,
            folds=_swap_symmetric_folds(s.A_ctx, 5, 17),
        )
        y = np.zeros(s.n_q, bool) if unsupported is None else np.asarray(unsupported, bool)
        w = result.warning
        print(key, draw, bool(result.hits), (w & y).sum(), (~w & y).sum(),
              (w & ~y).sum(), sum(result.diagnostics["query_ambiguous"]))
```

To replay the 20-seed exploratory controls with the final rule, run the following in the same environment. The earlier rule withheld whenever the final component would warn.

```python
from runpy import run_path

tools = run_path("tests/test_followup_support.py")
for kind in (
    "smooth", "mixture", "mortality", "supported_spike",
    "steep", "sparse_spike", "accelerating", "abrupt",
):
    results = [tools["_screen"](tools["_control"](kind, seed)) for seed in range(20)]
    print(kind, sum(r.diagnostics["n_warning_landmarks"] > 0 for r in results),
          sum(bool(r.hits) for r in results), sum(r.warning.sum() for r in results))
```

The following descriptive replay of five supported cases extracts sizes of the highest-risk halves at the strongest warnings. It uses the same frozen draws and decisions. It adds no independent trials. Each selected arm contributes its number withdrawn by the landmark plus its number still observed. The code prints counts and the minimum, median and maximum in the warning and withholding groups.

```python
from runpy import run_path
import numpy as np

v = run_path("docs/swarm/round7/followup_checks.py")
for case, (name, *_) in enumerate(v["CASES"]):
    if name not in {"ties_25", "window_25", "window_10", "window_05", "accelerating_05"}:
        continue
    sizes, held_sizes = [], []
    warnings = holds = flags = 0
    for draw in range(v["REPS"]):
        s, _ = v["make_fixture"](case, draw)
        s.validate()
        screen = v["screen_followup_support"](
            s, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx,
            folds=v["_swap_symmetric_folds"](s.A_ctx, 5, 17),
        )
        d = screen.diagnostics
        warnings += int(d["n_warning_landmarks"] > 0)
        holds += int(bool(screen.hits))
        flags += int(screen.warning.sum())
        for peak in d["strongest_warning_by_arm"].values():
            if peak is not None:
                size = peak["interior_n_withdrawn_by_landmark"] + peak["interior_n_at_risk_after_landmark"]
                sizes.append(size)
                if peak["withhold"]:
                    held_sizes.append(size)
    print(name, warnings, holds, flags, *( (len(z), np.quantile(z, [0, .5, 1]).tolist()) for z in (sizes, held_sizes) ), flush=True)
```

## Missing topics in follow-up queries

The pre-lock review found that an unrelated familiar topic could suppress a follow-up warning. The prior query check considered an entire history familiar when any sentence loaded on any retained axis. A partially observed history then inherited a fixed value on the missing axis, sometimes solely from centering. The original reviewed files at `686a266d` are identified by [SHA-256 digests](followup_before.sha256).

The corrected query screen uses the existing fold-specific indicator of sentence evidence on each axis. It keeps the structured and observed text contributions fixed. For each missing-axis pattern it computes the sum of the missing logit contributions jointly on each training row and allows the range of those sums, including zero. This preserves cancellation among axes. The lower and upper probabilities are averaged over folds as before. An upper score crossing a warning threshold produces a warning. The warning is marked ambiguous if no lower score crosses a warning threshold. The empirical range measures sensitivity. It has no confidence or identification guarantee and can increase false warnings. The diagnostic `n_queries_partial_axes_any_fold` counts queries missing some but not all retained axes in at least one fold. Such a query can also lack all axes in another fold.

### Reproduction and checks

The regression test `test_unrelated_topic_cannot_resolve_missing_followup_axis` extends the public 400-row follow-up unit fixture. Every combination of assignment, a binary manual feature, the original topic and a new independent topic occurs equally often. Only treated rows with manual feature 1 and the second value of the original topic withdraw at half the horizon. All others reach the horizon. Each of the three additional queries omits the original topic. Both treatment orientations gave the following results.

| Manual feature | Only familiar topic | Warning before | Warning after | Ambiguous after |
|---|---|---|---|---|
| 1 | blue, cyan | No | Yes | Yes |
| 1 | red, pink | No | Yes | Yes |
| 0 | blue, cyan | No | No | No |

Both versions selected the same 100 context patients including the same 50 in the affected arm at a score cutoff of 0.9174179968. The ATE bounds stayed at [−0.5625, 0.5] and reversed to [−0.5, 0.5625] under relabeling. These tied withdrawal times illustrate transfer of a selected warning to queries. They do not validate the continuous-time reference assumption.

The test also checks singleton, reordered and duplicate queries. A separate cancellation test checks nonzero centering placeholders, fixed observed contributions and the joint range. Direct comparison of the original and updated modules on the original and extended multimodal fixtures and seven independent tabular unit fixtures (smooth, mixture, mortality, supported spike, abrupt, steep and accelerating, seed 0), in both orientations, found identical training and validation arrays, context groups, timing decisions and withholding decisions. Only the two new query warnings and ambiguities changed in these checks.
