# PFN prior rounds — implementation plan for Claude

**Status.** Sections 3, 4 and 4.3 are implemented (`library profile`, `benchmarks/prior_rounds/update_policy.json`, designer paired feedback, baseline provenance). Round 1 was restarted on a revised library chosen by the first-comparison procedure of section 4.2: see the "Round 1 restart" deviation in `docs/design_notes/prior_rounds_protocol.md` and `benchmarks/prior_rounds/library/round_01.md`. The Round 1 figures below describe the library before that revision.

**Goal.** Make each round's change to the training distribution deliberate, measurable and testable. Preserve useful one-variable, randomized, homogeneous and null studies. Find out when the sampler produces them accidentally, especially in regimes meant to teach multivariable adjustment and effect modification.

**Scope.** Start with diagnostics and a reproducible comparison of candidate priors. Keep Round 1, active runs, frozen files, ledgers and scoring rules intact. This is a design handoff for the framework maintainer and prior designer. Keep it out of challenger and reserve-author inputs. No candidate below has been approved or trained.

## 1. What changes today

Read [the rounds workflow](prior_rounds.md), [the designer instructions](../benchmarks/prior_rounds/agents/prior-designer.md) and [the Round 1 rationale](../benchmarks/prior_rounds/library/round_01.md).

- After unsealing, `oci/rounds/evaluation.py::fold` archives validation and test specs and plugins. Training uses only the library selected for the run. Folding alone changes no sampling probabilities.
- A separate designer session gets the previous library, folded material and aggregate feedback by source, tag, description length (DL), feature count and context size. It is asked to replay prior programs and broaden weak areas. The instructions mention a complexity schedule. `benchmarks/prior_rounds/program.json` specifies challenge quotas, novelty rules and a rebuild cadence, but no quantitative rule for updating the prior or verifying the resulting change.
- Model weights usually carry forward. With the current cadence, rounds 1, 4 and 7 start from scratch. Rounds 2 and 3 warm-start. A gain over the previous checkpoint could come from extra optimization alone.
- Commit `e1b43e1` changed evaluation. The raw-X suite fits conventional estimators to the tabular covariates and tunes their hyperparameters on each round's visible validation split. The text/stream and explicit multimodal suites tune once on fixed validation cohorts. Program-level intervals are now primary for test and reserve endpoints. The grammar and PFN training procedure are unchanged.

Only Round 1 is available here. The evidence below shows concentration **within that prior**. A worsening trend across rounds remains untested. Adding examples of past failures can improve replay while leaving the probability of fresh related mechanisms almost unchanged.

## 2. Where diversity is lost

Round 1 tabular training draws 40% random grammar programs, 50% legacy families and 10% fixed named programs. Within the grammar, simple, medium and complex have weights 50/30/20% and maximum depths 1/2/3.

In `causal_programs/grammar.py`, trace `_Regime.sample` and `_sample_expr` through `causal_programs/program.py::_mechanism`.

1. Role counts guarantee at least one non-noise column overall. Each equation has its own eligible roles. An empty pool produces zero. The null regime deliberately forces the effect expression to zero.
2. One leaf probability is shared across a program. Its prior means are 90%, 73% and 56%. Even when a node expands, unary operators, repeated draws of the same column and constant leaves can leave only one input. Increasing maximum depth alone often does little.
3. A referenced input can be inert through cancellation, a constant missingness mask or an unvisited branch. A flat standardized effect score makes a crossover target zero. Conversely, a constant shift on the logit scale can yield varying risk differences through baseline risk. Count the expression and the realized effect separately.
4. Noise padding increases observed width without changing the equations. DL can also increase through rare parameters or column distributions. Neither measures how many variables influence treatment or risk.

### Reproducible exploratory results

At commit `0f07632`, I sampled 5,000 grammar programs per setting. Each column below is a separate Monte Carlo run. The final two rows use a separate **whole-library** sample of 2,000 studies per setting, including padding.

| Share of studies, % | Round 1 | A. Expressions only | B. Expressions, roles and mix |
|---|---:|---:|---:|
| Zero distinct inputs across all equations | 4.34 | 3.92 | 2.62 |
| Exactly one distinct input across all equations | 38.94 | 35.32 | 22.66 |
| At most one input in each equation, possibly different inputs | 89.16 | 72.68 | 56.58 |
| At least four distinct inputs across all equations | 4.96 | 15.02 | 30.54 |
| Treatment equation reads at least two inputs | 4.90 | 13.68 | 23.72 |
| Control outcome equation reads at least two inputs | 5.40 | 17.36 | 27.52 |
| Effect equation reads at least two inputs | 2.58 | 8.24 | 15.76 |
| Constant propensity | 31.84 | 29.50 | 24.84 |
| Nearly constant risk difference | 42.82 | 41.96 | 36.96 |
| Intended null | 25.36 | 25.36 | 23.72 |
| Realized zero effect | 34.66 | 34.80 | 30.90 |
| Zero effect **among intended crossovers** | 47.40 | 46.83 | 34.85 |
| Whole library with P ≤ 5 | 17.00 | 16.95 | 14.10 |
| Whole library with P ≤ 10 | 28.60 | 28.25 | 23.65 |

In Round 1, 330 of 1,906 programs declaring at least five non-noise columns read at most one input overall. The crossover row uses 465/981, 472/1,008 and 359/1,030. A produced richer expressions with little change in realized heterogeneity. B helped both, but its P ≤ 10 share came close to the existing lower bound of 23%. Treat B as a comparison point. Try intermediate settings before adopting it.

For perspective, a separate 1,000-study draw from the actual Round 1 tabular prior gave 18.1% nearly constant risk differences and 14.0% zero effects. The grammar findings apply to one branch. The multimodal stream needs its own audit.

**Reproduction recipe**

- Load the `grammar` block of `benchmarks/prior_rounds/library/round_01.json` with `causal_programs.Grammar.from_json`. For each configuration reset `rng = numpy.random.default_rng(81256)`. Alternate `sample_program(grammar, rng)` and `simulate(program, 928, rng)` on that same generator. Draws across configurations are unpaired.
- For each of `treatment`, `outcome`, `effect`, take distinct names from `causal_programs.expr.iter_refs`, including conditions. Take the union for program counts. Use float64 copies of the oracle arrays. Define `D = true_y1 - true_y0`. Constant propensity means SD below 1e-6, nearly constant D means SD ≤ 1e-4, and zero means max absolute D below 1e-6.
- A overrides medium and complex `expressions.leaf_prior` with Beta(2,3) and Beta(2,5), respectively. In both, deep-merge `op_alpha` overrides of 4 for `wsum`, 1.2 for `mul` and 0.6 for `if`. Retain all other base operators.
- B starts from A. Set simple/medium/complex weights to 0.35/0.35/0.30. For confounder, modifier and prognostic counts use beta-geometric parameters (1.5,4) in medium and (1.5,7) in complex. For dual use (2,2) and (2,3). Retain maxima, depths, top-level masses and padding.
- Use the `prior` in `artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01/train_args.json` for `library_small_p_fractions` with each in-memory library, 48 rows and seeds 0–1,999. For the separate actual-prior check use `sample_tabular_study(817165200 + 2*i, 928, prior=prior)` for i from 0 to 999.

## 3. Implement the audit first

**Framework maintainer.** Add a reusable profiler and a comparison mode alongside `oci/rounds/cli.py::library_check`. Produce a private JSON result and a short Markdown diff against the previous frozen library. Record library, plugin and preset hashes, code version, seeds, sample sizes, uncertainty and runtime. Make sampling deterministic without changing training RNG consumption. Label fallback presets explicitly and require the intended training preset for a definitive comparison.

| Layer | Required measurements |
|---|---|
| Structure | Declared roles, eligible counts, empty pools, distinct reads per equation and union, treatment–outcome overlap, unused roles, repeated leaves, depth, operator arity, branch use and P before/after padding. |
| Effective inputs | On a subsample, permute one base variable with its mask and indicators together. Recompute scores, propensity, control risk and D with original normalization, thresholds and intercepts fixed. Report RMS changes and counts above prespecified tolerances. Treat this as functional sensitivity. Correlated inputs can make permutations unrealistic. |
| Realized behavior | Cross-tabulate intended regime against zero, constant nonzero, varying one-sign and sign-changing D. Report SD and tails of D, propensity spread, clipping, overlap, and prevalence of each sign. Distinguish a missing modifier pool from a nonempty but flat expression. |
| Repetition | Report the most common expression structures, top-ten share and collision rate after consistent variable renaming across equations. Preserve repeated-variable identity, roles and operator order. Compare at equal draw counts and keep exact canonical hashes separate. |

Track both directions of confounding. With propensity e and risks p0 and p1, compute the large-sample crude contrast minus the mean causal effect on the simulated cohort.

```text
B = sum(e*p1)/sum(e) - sum((1-e)*p0)/sum(1-e) - mean(p1-p0)
```

Round 1 grammar draws had B above +0.01 in 22.50% and below −0.01 in 7.32%. Treatment and outcome were the same bare column in 13.08%. Check signed weights, shared inputs and correlated proxies before changing the prior. Equal frequencies need a scientific rationale.

Report by generating regime, source and P stratum, plus the actual training mixture. Use separate denominators for unavailable legacy expression data. Repeat across training context sizes. For Stream B, trace `sample_library_program` in `oci/tabular_pfn/program_prior.py` through `synthetic_data/longitudinal.py::_library_presence_mechanism`. Measure attempted, successfully bound and fallback episodes, presence reads and realized diversity on training records. Binding retries can preferentially remove complex mechanisms.

## 4. Turn aggregate feedback into a bounded update

**Framework maintainer first, then the sandboxed designer.** Agree on policy changes between rounds under the existing approval process. Put the rule in versioned settings and the designer instructions. Keep challenge quotas separate from training targets. Use the following as provisional development defaults.

### 4.1 Keep three performance signals separate

Use only the **unsealed test aggregates** from round N to prioritize performance gaps for round N+1. The designer report also contains validation results. Keep them labeled and separate. Validation can reflect interim baseline settings or reuse the cohorts that selected the raw-X settings. Exclude it from the update rule. Never use reserve results for this purpose.

| Question | Measure on the same source and context size | Decision |
|---|---|---|
| Where does the PFN make consequential errors? | CATE RMSE, ATE error, pooled heterogeneity skill and rank correlation. Check effect calibration slope and predicted versus true spread on fresh development simulations. | Investigate large errors or poor calibration even when the forest performs worse. |
| Where does a conventional estimator do better? | Paired RMSE difference, current PFN minus the round's tuned `causal_forest_raw_x` for tabular data or `causal_forest_explicit` for records. Positive favors the forest. | Identify weaknesses within this round. The raw-X comparator can change every round. |
| Is the PFN improving? | From round 2, compare current and previous checkpoints on identical fresh cohorts. Use the existing G1 skill and G2 RMSE differences. Positive G1 and negative G2 favor the current model. | Judge progress directly. Changes in the margin over the forest across rounds cannot isolate PFN progress. |

**Framework work in `oci/rounds/report.py`.** The current designer tables show separate method estimates with cluster intervals. Add paired differences on shared cohorts within permitted groups using `paired_difference(..., program_key=PROGRAM_KEY)`. Report `programs`, `program_ci_low` and `program_ci_high` for each difference. Use the existing nested bootstrap so a record program appearing on several patient worlds counts once. Never subtract two marginal interval endpoints. Keep these diagnostics exploratory and preserve the preregistered endpoints and Holm adjustments. Send only allowed aggregates to the designer.

### 4.2 Choose the next library

1. **Separate coverage gaps from prediction errors.** Measure coverage directly on training draws. For performance comparisons with fewer than five independent programs, a missing interval or a program-level interval spanning zero, probe the hypothesis on fresh development simulations before assigning it weight. Repeated draws and context sizes do not increase the independent program count.
2. **Specify the proposed change.** For each supported weakness, record the evidence, hypothesized cause, sampling parameter, desired realized change and falsification test. For example, if intended crossovers vanish because the modifier pool is empty, vary modifier and dual counts separately from leaf probability. If many weak confounders are missing, measure how many distinct inputs materially influence *both* propensity and baseline risk. A longer outcome expression alone cannot establish this.
3. **Compare a fixed candidate set.** Include unchanged, A, B, an intermediate setting and a role-only ablation. Keep the top-level mixture fixed for this first comparison. As initial grammar targets try 20–35% with at least four distinct reads, ≥10% multivariable effect equations, ≤35% zero among intended crossovers and ≥15% exactly one input overall. Preserve intentional null mass and the whole-library P ≤ 5 and P ≤ 10 bands of 10–20% and 23–37%. Check the simple stratum, overlap, effective inputs, binding success and compute cost for regressions.
4. **Choose conservatively.** Predefine tolerances and independent confirmation seeds before comparing. Reject candidates that break guardrails. Among the rest, minimize summed distances outside target bands scaled by their tolerances, breaking ties by smallest change from the previous prior. Require corresponding gains in functional sensitivity. Report infeasible targets or inconclusive differences and retain the baseline if necessary. Reassess deficits each round. Avoid an automatic upward ratchet in depth.
5. **Budget replay separately.** Assign a fixed total probability to replay, normalize within families and retain earlier named and legacy coverage. Track each folded spec by hash, plugin provenance and disposition. Pair replay with fresh parameter, sign, covariate and interaction variants. Report exact replay mass separately from the probability of sampling those families afresh.

**Concrete rule for subsequent rounds.** Map each actionable feedback tag to a measurable event in fresh grammar draws. For example, define a substantial crossover as at least 5% of rows with risk difference below −0.01 and at least 5% above +0.01.

- Prioritize absolute error or calibration failures that exceed prespecified tolerances and recur on fresh development families. Fill remaining slots with supported within-round forest gaps, ranked by the positive program-level lower bound of excess RMSE. Cap the list at two distinct weaknesses. Use the paired checkpoint comparison to flag regressions for investigation.
- Try raising each selected event's frequency by 2 or 5 percentage points relative to the last frozen prior. Profile the joint change because tags overlap. Cap the total mass moved between top-level branches at five percentage points per round. These are pilot settings. If the event is already common, investigate estimation or calibration before adding mass. If the grammar cannot produce the event, move to section 5. With no supported weakness, address measured coverage gaps only.

Save the previous value, target, achieved value, intervention and next-round result for each decision in the private rationale. On later rounds, compare the old and new checkpoints on the same fresh programs. A change in raw scores across different challenge sets confounds model progress with challenge difficulty.

**Resolve the record mismatch.** `fold` copies both kinds. `_parse_library` accepts only tabular named programs. Add a tested route for compatible record mechanisms on training records, or document a validated tabular analogue with a new hash and provenance. Explicitly list deferred cases. Never silently drop a record spec, relabel its kind or reuse evaluation patients.

### 4.3 Verify which validation data selected the baseline

**Framework maintainer.** The current `validation_tuned` status check and Part B file hashes can accept a previous round's raw-X settings at preregistration. They establish that the selected file stays fixed after preregistration. Add a check that it came from this round's validation run.

- In `scripts/tune_cate_baselines.py`, emit a machine-readable record tying the selected settings hash to the suite, round, split, validation manifest hash, tuning grid hash and tuning report hash. Derive the manifest hash from the reader. The current report already contains it. Keep cohort identifiers out of designer feedback.
- In `oci/rounds/prereg.py`, verify raw-X provenance against the current round's visible tabular validation manifest, approved grid and installed settings before preregistration. Pin the evidence in Part B and verify it again at sealing. Allow identical winning settings across rounds when a fresh tuning run supports them. Preserve one-time tuning for the two record suites while their validation inputs and grid remain fixed. Apply the new checks prospectively.

## 5. Escalate to a new grammar only if needed

If configuration changes leave persistent gaps, introduce an opt-in version with explicit probabilities for intentional simplicity, eligible role sets and distinct inputs per equation. Draw shared confounder sets and signed contributions deliberately. Retain sparse draws. If the problem is missing functional forms, add a family of composable operators or a new mechanism family and evaluate unseen combinations separately.

Preserve the probability law used for novelty. A hidden retry-until-complex filter or a switch to sampling without replacement changes probabilities. Update the sampler, canonicalization, full `description_length`, record `mechanism_description_length`, regime marginalization and applicable named-program probabilities together. Verify normalization on a tiny enumerable grammar and compare empirical frequencies to scores. Keep v1 replay and existing hashes stable. Recompute future novelty thresholds through `oci/rounds/state.py::compute_thresholds`.

## 6. Tests and decision to advance

- Add fixtures for repeated inputs, two equations using different single inputs, inactive branches, exact cancellation, an empty crossover pool, deliberate nulls, constant logit shifts, padding and binding failures. Exercise stale audit hashes, small feedback groups, replay normalization and incompatible record specs.
- Test that changing validation scores alone leaves the update unchanged. A stronger forest with identical PFN predictions must leave G1 and G2 unchanged. Check paired interval signs, one program repeated across worlds, and the absence of a previous checkpoint in round 1.
- Reject stale raw-X evidence, a mismatched validation manifest, a changed grid and substituted settings. Accept a current-round rerun with identical winners and valid reuse of the fixed record suites.
- Run the relevant suites below. Include the candidate comparison and regression results in the private handoff. Integrate any approved readiness check with both library checking and freezing so an outdated audit cannot authorize a changed library.

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/thisenv/bin/python -m pytest -q tests/test_causal_programs.py tests/test_program_prior.py \
  tests/test_multimodal_programs.py tests/test_rounds.py tests/test_rounds_heldout.py \
  tests/test_rounds_barriers.py tests/test_baseline_tuning.py
```

- In the authorized designer session, deliver the next library and rationale with a before/after table, decisions and unresolved tradeoffs. Run `PYTHONPATH="$PWD" ~/thisenv/bin/python -m oci.rounds library check --round N` for the draft. Follow the existing review and freeze workflow. Keep sealed inputs and the permanent reserve out of tuning.
- For a subsequent approved training experiment, compare equal-budget continuations from the same checkpoint on the old prior, replay alone and replay plus the revised grammar. Match architecture, optimizer, seed sets and steps. On independent development families measure CATE RMSE, mean bias, calibration slope of true on predicted effects where defined, predicted versus true spread, rank correlation and spurious variation under nulls. Check small-P retention. Keep the official fresh challenge and its preregistered endpoints intact.

**Success means better prediction on fresh mechanisms with preserved performance on simple cases.** More varied syntax, better replay scores or higher DL alone cannot demonstrate that result.
