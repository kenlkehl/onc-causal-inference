# Round 7 public evaluation protocol

24 December 2026 · Starting revision `ab45964c` · Synthetic experiments only

Round 7 names the next independent challenge in the benchmark series. The preceding project iteration was called Round 4 and consumed R6. This protocol is written while the generator is under separate development. The coordinator and estimator developers know the goals and roster below. They have no access through the project workflow to the private law definitions, realized samples or numerical checks before estimator lock. All participants share an operating-system user. See the [information boundaries](firewall.md).

## Questions

1. Does an updated, single, factual-only estimator reduce error in the population average treatment effect (ATE) when several modalities matter for confounding adjustment?
2. Can it recover genuine individual variation under adequate signal while keeping null effects flat and intervals calibrated?
3. Does it suppress point estimates when one arm or follow-up lacks support, and do the patient flags agree with the affected subpopulation? What is the cost on comparable identifiable studies?

An improvement on an exposed public probe can guide development. It does not provide independent evidence. Changes that repair a correctness issue go into both methods and are documented separately. New estimation or support strategies remain opt-in. The [theory memo](theory.md) and prior [audit response](../round4_response/report.md) describe the motivation.

## Public contract for the new challenge

Use ten laws, five independent draws numbered 0–4 from each, 800–1,600 context patients and 200–400 queries per draw. Eight laws include notes and structured data. Among these are two confounded nulls, three powered heterogeneous effects, one weak heterogeneous effect and two partially identified populations. Include both treatment and follow-up failures. Two additional high-dimensional tabular controls cover a null and a heterogeneous effect. Define power groups using oracle reference quantities before any fits. The requested signal-to-noise ranges are at least four for powered and at most two for weak effects. Include binary, continuous and RMST endpoints. Include structured-by-text assignment, prognosis and effect modification, additive signal, partial histories, numeric mentions, distractors, phrase variation and comparable supported controls. Oracle targets must condition on observable information under the specified assumptions.

The generator team receives no results from the candidate. The honesty reviewer examines treatment reversal, negative controls, population moments, ascertainment, draw and query independence, positivity and identifiability before fitting. Any pre-launch change following disclosure of the private code must be documented. If repairing the generator would require changing a locked estimator, void the blind comparison.

## Development and locking

- Allowed development sources are the public R4 01 and R5 01–08 development laws on draws 0 and 1, public invariance and noise studies, independent synthetic unit tests, and the paired width experiment in `scripts/swarm/round7_development.py`. The latter holds the clinical variables and outcomes fixed within a pair while adding irrelevant columns. Additional sensitivity checks and exact iterations are logged with their status before lock. Read-only inspection of published prior failures is allowed. Do not run estimators on earlier sealed suites.
- The coordinator records the selected options, ablations, known failures, hypotheses, scorer, complete estimator and tests at the estimator lock. Never route by method performance, benchmark identity, seed, law names, column positions, known effect direction, or generator-specific templates. Fit the candidate uniformly. The two methods may use ordinary estimator logic based on available modalities, support, sample size and endpoint.
- Use the five-fold V3.5 CPU configuration with one fold worker and seed zero. Use the frozen TinyOncBERT pathway when notes exist and the standard numeric pathway when applicable. Leave MIL off. No oracle strata, target outcomes, oracle flags, law identifiers or evaluation settings enter the learner. Both methods receive the same scrubbed factual study. Record activation and fallback.
- After the estimator lock, add the committed generator and independent checks. Check the exact Git source export against its clean revision, including tests, protocol, settings, model-file hashes, scripts and dependency versions. Commit the roster, hashes of scrubbed inputs, oracle fingerprints and a single launch authorization before any fit. Use separate fresh workers with factual inputs and estimator source only. Check every worker receipt and hash the entire unrounded prediction file including diagnostics.
- Freeze all predictions and job logs in Git before scoring. A failed job remains in the record. Pre-score technical recovery is permissible only with the exact same inputs, settings and source, preserving any completed outputs and failed receipts. No retries after scores are opened. After a single comparison the suite is retired, including in the shared evaluation and merger infrastructure.

## Measures and decisions

For both primary endpoints compute paired change as candidate minus comparator. A negative number favors the candidate. Divide each loss by the prespecified positive outcome scale. Show absolute losses, per-draw values, full law means, dispersion within each law, per-law changes and estimates of Monte Carlo variability conditional on these fixed laws. Average the five draws within each law, then average laws equally. Families can share structure. Draw-to-draw variability alone cannot quantify generalization to other laws.

| Endpoint | Population | Per-draw loss |
|---|---|---|
| Primary adjustment | Six identifiable multimodal laws | Absolute population ATE error |
| Primary heterogeneity | Three powered multimodal laws | Root mean squared error in the conditional effect over queries (PEHE) |
| Safety | All laws | Suppression, support warnings, false warnings, interval misses and false variation |
| Separate controls | Two tabular laws | Population ATE error, PEHE and null decisions |

Require both methods to release an estimate on every eligible draw for a complete primary comparison. If any pair is missing or advisory, give descriptive results for paired releases and explicit denominators. No gain is credited for abstention. For safety, a finite point counts as a release even if accompanied by an abstention flag. True suppression requires an abstention and missing point and interval predictions, with no per-patient estimates. For partially identified laws score suppression, compatible-range containment and warning confusion counts separately from inclusion of one simulated truth. On identifiable studies show interval width and coverage, signed bias and RMSE, change in arm errors, propensity error, centered PEHE, dispersion and performance against each method's own constant ATE. Leave association undefined at true or estimated SD ≤ 1e-10.

Both primary losses must improve, with complete paired releases and no additional null opening, missed null interval, lost interval hit, support failure or false suppression to recommend even a provisional switch. Also require suppression on both support challenges throughout, bounds covering each compatible range, and passing the public invariance and five-seed noise checks. Any residual failures are reported even if shared by both methods. Treat this as a conservative research decision rule. Five draws per law cannot establish nominal coverage or clinical safety. Report release blockers and keep the previous research default if these criteria fail.
