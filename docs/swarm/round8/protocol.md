# Round 8 analysis plan

25 December 2026 UTC · Starting point 60fe614d · All data synthetic

The [challenge](challenge.md) at cb65675e fixes the questions for the private study designers. This plan precedes full pipeline development fits and any access on the estimator side to private source, samples or results. Public component work already includes toy linear probes of missingness, order, distractors and vocabulary transfer. The [firewall](firewall.md) and the source and data commitments are procedural controls on a shared account.

## Which information helps?

Hold the repaired CPU V3.5 estimator fixed. Use seed zero, five outer folds, one fold worker, frozen TinyOncBERT and the usual numerical text processing where applicable. Leave experimental phrase, sparse, midpoint, joint support, follow-up and MIL options off. Fit all four configurations on each of 96 paired studies.

| Mode | Available information in addition to the existing streams |
|---|---|
| off | None |
| presence | Whether the feed is available, visit frequency, dates, timing and recording patterns, including missing versus observed empty code systems |
| bag | Also unordered content of settings, diagnoses and procedures |
| sequence | Also the placement of that content in time |

**Primary comparison** is sequence minus off. Also publish presence minus off, bag minus presence, sequence minus bag and bag minus off. These are fixed diagnostic contrasts. Do not pick an alternative winner by its result. No information from queries, held-out outcomes, law names, study IDs, oracle strata, draw numbers or feature names may determine the training vocabulary or the model. All modes get identical anonymous payloads. On the two tabular controls expect identical estimates and decisions across the four configurations. Demonstrate activation with actual attached widths and with changed predictions. Width alone cannot establish predictive value.

**Separate noise experiment.** Test a single opt-in wide-input intervention against off, with encounters off, on public development studies. Examine absolute clean and noisy PEHE, assignment and outcome prediction, ATE and null behavior alongside ratios. Include sparsity, interactions, dense alternatives and correlated predictors. Use the five public 200-variable checks as development data. If the intervention is credible, register it in the method lock as a fifth, exploratory comparison against off. Evaluate this version independently on the same two prespecified high-dimensional tabular controls. No pooling of the two interventions, claims of improved multimodal estimation from a tabular result or change to the encounter comparator. If the intervention fails public development, report the failure. None of the secondary results qualifies a default switch.

## Measures

Use the full recorded baseline and population targets in the challenge for every mode. Suppressing access to an input can both omit confounders and remove information that defines a conditional target. Loss differences combine these mechanisms with estimation cost. The target is treatment 1 minus treatment 0 at assignment.

| Co-primary endpoint | Cases | Loss for one draw |
|---|---|---|
| Adjustment | 3 multimodal null, 4 powered, 1 weak law (64) | Absolute error of the population ATE divided by the law's outcome scale |
| Heterogeneity | 4 powered laws (32) | Root mean squared error of the conditional contrast on all query patients (PEHE), divided by the same scale |

Negative changes favor the added information. Average within law and then equally across laws. Compare exact stored losses for ties. Give within-law counts and absolute scores. For the Monte Carlo SE of a mean change, sum the sample variances of the paired changes divided by the respective paired count across laws, take the square root and divide by the number of laws included. Leave the SE undefined for any included law with fewer than two pairs. This assumes independent draws and conditions on the fixed laws and joint release. Also show concentration by law and sensitivity to leaving each law out. Eight draws do not establish coverage or generalizability.

Use the Round 7 conventions for signed bias, intervals, nuisance error, arm RMSE, centered PEHE, true and fitted spread, comparison to each method's constant estimate and null gate openings. Closed intervals are checked at the population target, with exact zero for null safety. Count an opening on the union of a positive selected coefficient and predicted SD over 1e-10. Separately count estimation on controls, weak signal and partially identified cases. Report support results for the affected mechanism, the union, and false warnings on supported patients. Ambiguity without a localized warning stays separate. A compatible range requires both endpoints within absolute tolerance 1e-10. A single truth inside the reported bounds is a different result.

A withheld result requires abstention, a reason and missing ATE, SE, both endpoints, arm and conditional estimates. Count a finite point with an advisory as a release for safety. Compare losses only on identifiable simultaneous non-abstentions, with every missing pair reported. Never reward a withdrawal as reduced error. Incomplete primary denominators veto the switch.

## Decision

Keep off unless **all** of the following hold for sequence.

- Both co-primary means fall strictly on complete paired data. Do not introduce an identifiable withdrawal or advisory, a null opening or null miss, or lose an interval hit on any identifiable study, including controls.
- Withhold in every structural case and contain each compatible range. Do not lose any combined or correct-cause warning for an affected patient, or introduce a warning on a supported patient.
- Preserve control predictions and decisions. Pass the unchanged public invariance, small sample, RMST, null and five individual noise checks, including the 1.25 PEHE ratio and the ATE guard. Check one-ULP categorical localization separately along with the encounter-specific invariances, activation, and information isolation. A shared failure is a veto even when neither model uses encounters on that test.

This is a conservative research decision, not certification for patient use. Keep all losses visible after a veto. A poor public result prevents promotion but need not prevent a blinded scientific test of the information in the new modality.

## Boundaries and order

Allowed development material consists of invented examples, the public R4 01 and R5 01–08 development studies on draws 0 and 1, public invariance and noise probes and width simulations. Record what is actually used, including failed experiments. Reading earlier reports is allowed. Do not fit any earlier sealed law. The second Gemini critique of b2c24298 concerns the retired panel. It arrived after the new challenge was committed. Do not transmit its particulars to the private designers or alter their brief to optimize a result.

1. Commit the prediction and scoring sources, settings, tests, public checks and hashes of the independent private deliverables before disclosure. Verify the scoped Git inventory, dependency versions, offline encoder files and worker import restrictions.
2. Commit the matching independent generator, review and reference checks. Verify the data contract and the frozen roster. Bind the source, settings, original studies, stripped inputs, payloads, truths, plans and launch in Git before fitting.
3. Run fresh offline workers on one anonymous factual payload each. Preserve attempts, outputs and failures. Only documented technical recovery before scoring with identical inputs, source and settings and preserved receipts is allowed. Never retry by result.
4. Commit unrounded predictions, out-of-fold arrays, diagnostics, receipts and logs before computing comparative scores. Regenerate the inputs and truth, reconcile every expected pair, independently recount results, publish the reports and retire the panel. Invalidate the blind claim if the information boundary fails. Do not change the locked analysis in response to disclosed cases.
