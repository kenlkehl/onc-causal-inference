# Automating PFN prior updates between rounds

Plan, 2026-12-12. Implemented as `python -m oci.rounds library optimize`; current behavior is described in [Prior rounds](../prior_rounds.md) ("library optimize").

## Goal

Implement a reproducible, code-driven update for rounds 2 onward. Given the previous frozen library, the permitted aggregate feedback, folded programs and a versioned policy, the framework should be able to propose the next library **without an LLM choosing parameters or selecting the winner**. Keeping the current grammar is a valid result. Preserve user review before adoption and the existing commit, audit and freeze workflow.

The prior designer agent remains available for scientific questions, new mechanism families and changes to the search space. Keep the independent challenger and reserve roles intact. Implement this as a framework change outside the restricted designer session. Use fixtures to demonstrate it. Leave active runs, frozen libraries, ledgers, novelty rules, evaluation endpoints and sealed inputs alone.

## 1. Start from the current implementation

Read [the update policy](../../benchmarks/prior_rounds/update_policy.json), [the workflow](../prior_rounds.md), [the designer instructions](../../benchmarks/prior_rounds/agents/prior-designer.md) and [the original plan](../pfn_prior_rounds_plan.md). Commit `3a58ecf` supersedes parts of the original plan. The five-way comparison already selected the restarted Round 1 library. Never rerun A/B/intermediate as an automatic step. From Round 2 use `unchanged`, `step_2pp` and `step_5pp`. Use the current Stream C implementation for eligible record programs.

Reuse these components.

| Existing code | Work to add |
|---|---|
| `oci/rounds/report.py` computes paired differences and independent program counts | Export a typed, allowlisted aggregate input alongside the designer Markdown. |
| `oci/rounds/profile.py` simulates candidates, measures effective inputs, checks guardrails and ranks fixed targets | Generate candidate libraries, score round-specific objectives and combine confirmation runs. |
| `oci/rounds/cli.py` checks readiness for freezing | Verify that the proposed bytes match the recorded decision and that all required comparisons ran. |
| `oci/rounds/barriers.py` isolates designer inputs and returns a patch | Give deterministic code the same limited inputs and review path without launching an agent. |

**Critical gap.** The current profiler can measure a tag's event without rewarding improvement in it. For example, a candidate might improve substantial crossover coverage while leaving all six standing targets unchanged. The current tie-break can favor the unchanged library. Also, a successful freeze audit establishes that a comparison accepted a library. It does not establish that the library won the prescribed search.

## 2. Build a deterministic entry point

Add `oci/rounds/optimizer.py` with separately testable functions for evidence selection, target construction, replay, candidate generation, scoring and confirmation. Expose the optimizer under `library`. The proposed command below uses Round 2 as an example.

```bash
PYTHONPATH="$PWD" ~/thisenv/bin/python -m oci.rounds library optimize --round 2 --jobs 8
```

The command writes a **private proposal** under `artifacts/prior_rounds/library_candidates/round_NN/`. Use separate directories for screening, exploration and each confirmation set. Produce a reviewable library, rationale, decision JSON and patch. Never overwrite the canonical library, commit, freeze, launch training or call an LLM from this command. Make a read-only replay/verification mode available.

Version the optimizer settings in the designer-only policy. Encode thresholds, parameter bounds, proposal budget, event mappings, selection rule, seeds and tie-breaks as data. Reject unknown metrics, invalid bounds and ambiguous settings. Treat numerical defaults suggested below as provisional. Introduce changes to the current selection rule through the existing between-round approval process. Preserve the old profile and audit behavior for historical rounds.

### Input boundary

- Have the trusted orchestrator verify that round N−1 is frozen, unsealed and folded and that N is open for design. Export the previous library hash, permitted folded index, policy and preset identities, and the approved aggregate feedback. Keep ledger and sealed-root access out of the optimizer worker.
- Export JSON from the unsealed **test** summary only. Allowlist source, model family, approved group, metric, paired estimate, interval and independent program count. Exclude validation, reserve, individual cohorts, program identities, patient rows and free text. Never parse Markdown or pass the full summary to the worker. Keep folded programs separate from performance data. Do not reconstruct per-program scores.
- Use the designer isolation already in place, including read-only training caches. Keep the policy, candidate libraries and detailed results away from the challenger and reserve author. Test this path with the LLM unavailable.
- Missing, stale or malformed evidence is an input error. A valid report with no supported weaknesses is a normal coverage-only round. Keep those outcomes distinct.

## 3. Choose what to improve

Use the previous round's aggregate tag groups. Keep sources and model families separate. A tag and a context-size group can each describe the same studies. Never count them as independent replications.

1. Give first priority to absolute CATE error or calibration failures beyond prespecified tolerances that recur on fresh development simulations. Define a versioned format for these aggregate probe results with model, simulator, seed and protocol provenance. If the required tolerances or probes are missing, flag the hypothesis and continue with eligible signals. Never infer calibration from rank correlation.
2. Next consider the paired CATE RMSE difference, PFN minus the appropriate tuned forest. Require at least five independent programs and a positive program-level lower confidence bound. Rank by that bound. Treat smaller or uncertain groups as requests for development probes. Use G1/G2 on identical cohorts to flag checkpoint regressions separately.
3. Deduplicate by event, break ties deterministically and choose at most two actionable weaknesses. For each, use `tag_events` and a policy entry specifying the relevant source, measured event, desired direction, saturation threshold and any required functional check. Explicitly flag already-common events, incompatible sources and unmapped tags such as `measurement-error`. A problem confined to rendered records needs evidence connecting it to a grammar change.
4. If no actionable weakness remains, target each standing metric outside its band. If none are outside, retain the grammar. Continue required replay accounting in either case.

Write the reasons for including or excluding each signal. Treat subgroup comparisons as development evidence. A large error does not establish that the corresponding mechanism is underrepresented.

## 4. Construct comparable candidate libraries

### Hold replay constant

Build the next round's replay inventory once and share it across all three candidates. Retain previous named programs and legacy coverage, deduplicate canonical hashes, verify plugins, normalize by tag family and apply the policy's replay budget. Define the split between original named examples, exact replay and fresh variants explicitly so accumulated programs cannot silently dilute the rest of training.

Route eligible folded record programs only through `stream_c.record_programs`, respecting the current 0.10 cap **within Stream C**. Check required columns against the documented training cache and record deferrals. Generate variants only through approved, seeded transformations with new hashes and provenance. Flag unsupported cases for review. Keep evaluation records out of training.

Keep two references. The frozen N−1 library is the audit baseline. The N library with required replay and unchanged grammar is the optimization control. Report the effect of replay separately. If replay alone violates a guardrail, stop for review instead of hiding the violation in a grammar change.

### Translate event targets into parameters

A step of 2 percentage points means moving a measured frequency from, for example, 12% to 14%. Multiplying an operator weight by 1.02 has no such guarantee. For each step size, set joint goals relative to the frozen baseline. In coverage mode move toward the nearest band boundary and cap the change there. In feedback mode respect saturation limits and guardrails. Flag infeasible goals explicitly.

Begin with a bounded, seeded search over existing JSON parameters. Use policy-defined ranges relative to the previous grammar, with positive weights and normalized probabilities. Start with the parameter groups below.

| Measured deficit | Parameters to explore | Check for unintended effects |
|---|---|---|
| Too few effective inputs | Medium/complex leaf priors, per-role counts, weighted sums, regime weights | Effective sensitivity, repeated inputs, simple-study share, cost |
| Few realized crossovers | Modifier and dual counts, effect-relevant expression weights, effect-regime probabilities | Zero among intended crossovers, sign changes of meaningful size, deliberate nulls |
| Few useful interactions | Multi-input operator weights and eligible role counts | Inactive branches, cancellation and genuine joint dependence |
| Missingness or link coverage | Existing missingness and link probabilities | Actual mask use, overlap and realized risk differences |

Some knobs affect all three equations. Measure all outcomes after each joint change. Initially hold depth, operator vocabulary, padding, legacy weights and top-level mixture fixed unless explicitly enabled in policy. Always enforce the five-point cap on total top-level mass moved. Preserve the sampling law and description-length scoring. Never reject and redraw programs until a desired event appears.

### Search without retraining the PFN

- Start with a small deterministic search, for example up to 32 unique proposals per step including single-parameter and joint perturbations. Try multiplicative factors of 0.8 and 1.25 for positive weights and Beta parameters within approved bounds. Preserve fixed zeros and normalize only probability vectors. Generate proposals in a fixed order, deduplicate by serialized content and use bounded local refinement within the budget. Record every proposal and reason for rejection. No new optimization dependency is needed initially.
- Screen cheaply on fixed simulation seeds using the relevant profiler layers. Shortlist a few proposals per step for full exploration profiles. Reduced profiles can never qualify for confirmation or freeze. Keep candidate plugin paths valid when staging files, and verify the final canonical paths and hashes.
- Choose one representative per step by closeness to its joint goals subject to the full constraints. Label missed goals and report achieved changes. Lock the finalists before opening any confirmation results. Do not train a model for each candidate.

## 5. Make the selection rule explicit

Extend the existing `evaluate_targets`, `rank_candidates` and `compare` path with a versioned objective. Use one scoring implementation for the optimizer, reports and verification. Retain the original static score as a separate reported field.

1. Reject incomplete profiles, guardrail violations, excessive top-level movement and failed functional checks. Use the actual round presets, all applicable layers including Streams B and C, and the same sampler code, cache manifest and settings for every comparison.
2. In coverage mode minimize the existing summed scaled distance outside standing bands. In feedback mode require a material improvement in selected events over the replay control and limit deterioration of standing coverage by a prespecified tolerance. Keep protected bands and functional checks in force.
3. Compare all finalists against **one common objective**. Before search, set each selected event's common goal to its baseline frequency plus the largest policy step, capped at its approved ceiling. Compute remaining shortfall divided by the event tolerance, floored at zero. Sum these terms plus the standing score with fixed policy weights. Count overlapping objectives once. Use step-specific goals only when constructing the two finalists. This prevents candidates from winning by setting themselves easier targets.
4. With two weaknesses, require improvement in each or report that the joint change is infeasible. Prefer smaller changes on practical ties, then a stable content hash. Require a minimum gain over unchanged that accounts for simulation noise. A tied or inconclusive result keeps the control.
5. Run the same locked candidates on every policy confirmation seed set, with separate immutable outputs. A conservative initial rule requires the proposed winner to pass all checks and beat the control by the declared margin on every set. Resolve multiple qualifying candidates by mean confirmation score and the same tie-breaks. If none qualifies, keep the eligible control. Never change the search space or reroll seeds after seeing confirmation.

**Worked example.** Suppose substantial crossover rises from 12% to 14% and 17% in the two proposals. With a common 17% goal and a 2-point tolerance, the event penalties are 2.5, 1.5 and 0. If standing scores are equal and both gains are supported, the 17% candidate wins. If it violates the cost limit, reject it. If the remaining 14% gain is indistinguishable from simulation noise, retain unchanged.

Use an explicit uncertainty rule for small frequency changes. For example, reuse the profiler's difference intervals on confirmation draws for each selected event, requiring a positive lower bound for an increase. Use the actual denominator for conditional events. Identical RNG seeds do not guarantee paired programs when grammar draws follow different branches. If the budget cannot resolve a proposed step, report it as inconclusive.

## 6. Verification and escalation

Record the prior and control hashes, feedback and policy hashes, optimizer and simulator versions, presets, plugin and cache identities, search budget, seeds, rejected proposals, component scores, achieved changes, confirmation results and winning bytes. Separate runtime and paths from deterministic decision content. Reuse cached profiles only when all relevant inputs match. Worker count and job completion order must not change the decision.

For rounds using the new policy, extend `profile_readiness` and `comparison_problems` to verify the complete decision against the reviewed, committed library. Recompute rankings from saved metrics and verify the control, required finalists, all seed sets and winner hash. Keep the existing final full profile against N−1. A single acceptable comparison cannot substitute for this evidence.

Return a short review list for the agent when an event is unmeasured, apparently unreachable within bounds, already common despite persistent errors, or requires new operators, clinical assumptions or data modalities. A finite search cannot prove structural impossibility. Any approved extension gets its own tests and a new policy version before another search. Have the agent review exceptions only. Keep the automatic decision and any human override separately attributable.

## 7. Acceptance tests and handoff

Add `tests/test_rounds_optimizer.py` and extend the existing profile, barrier and freeze tests.

- With synthetic fixtures, reproduce a coverage-only update, a supported tagged weakness, two overlapping tags, an inconclusive result and a valid no-change decision. Verify that no routine path calls an LLM.
- Changing validation or reserve data cannot affect selection. Reject invalid aggregate sources, stale inputs, missing confirmations, tampered scores, a substituted winner and a previously rejected candidate. Check that a repeated record program counts once across worlds.
- Test replay mass conservation, duplicate hashes, unknown plugins, record routing, unsupported columns, inactive Stream C and missing required caches. Verify consistent results with one and multiple workers.
- Include a small end-to-end fixture from exported feedback through proposal, verification and a mocked freeze. Keep production audits strict. Preserve Round 1 sampling and existing description-length results.

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/thisenv/bin/python -m pytest -q tests/test_rounds_optimizer.py tests/test_rounds_profile.py \
  tests/test_rounds.py tests/test_rounds_barriers.py tests/test_rounds_heldout.py \
  tests/test_program_prior.py tests/test_causal_programs.py tests/test_multimodal_programs.py \
  tests/test_rich_stream_c.py tests/test_prior_rounds_docs.py
```

Update the workflow, policy schema, designer instructions and orchestrator guidance together. Deliver a fixture decision report with the proposed parameter diff and reasons for accepting or retaining the control. In a separately approved training experiment, compare equal-budget training on the old prior, replay alone and replay plus the optimized grammar. Judge value on fresh mechanisms by prediction error, calibration, ranking and simple-case retention. Better simulator coverage alone is insufficient evidence of a better PFN.

## 8. Rules as implemented (revised after the 2026-12-12 methods review)

The review found that several first-cut rules could not do what the plan intends. These rules replace them before any optimizer run; `prior_rounds_protocol.md` ("Deviations") logs the change.

- **Confirmation (replaces the conservative per-set rule of section 5, item 5).** On every confirmation set, a finalist must pass every guardrail and functional check, have a positive objective gain over the control, move every selected event in its direction (its functional counterpart moving as the event spec's `functional_direction`, `same` or `opposite`, says), and raise the standing score by at most `max_standing_increase`. Across the sets, its mean gain must reach the **required gain**, and in feedback mode each selected event's improvement must have a positive Newcombe lower bound on the confirmation draws pooled over the sets (counts summed; `confirmation.event_rule: pooled_newcombe_lower_bound_positive`; the sets' seeds are validated pairwise distinct, so the draws are independent). Requiring a supported event on each set separately had little power at the profile sizes the budget allows.
- **Required gain.** The smaller of `objective.min_gain` and the objective gain of fully reaching the smallest step's goal on one searched goal measure (event or standing weight times the goal's move over its tolerance; a goal capped at a band boundary or saturation counts its capped move). With a fixed `min_gain` of 0.5, a 2-point step at a 0.05 tolerance (gain 0.4) could never qualify even when fully achieved.
- **Search space.** A grammar samples only through its regimes, so a `base.*` path every regime overrides is skipped as "shadowed in every regime" (round 1's regimes override all six roles, so the policy's role groups name regime paths), and a proposal whose sampling law, the library with every regime resolved, equals the control's or an earlier proposal's is skipped. Each factor applies to round N−1's value of its own path (a base change and an inheriting regime's change never compound). The changed entries of one probability vector are applied together and renormalized once, over the entries outside the spec's `hold_fixed` (the effect-regime crossover share moves against benefit and harm with the null share held, so a crossover search does not shrink deliberate nulls).
- **Practical ties.** Change sizes are compared at 9 decimals, so reciprocal factors (0.8 and 1.25) are the same size; among tied candidates the smaller change wins, then the better score, then the content hash.
- **Screening.** A screening profile keeps every layer a searched goal needs (`mixture`, `realized`, `stream_b`, `stream_c`); finalists are ranked on the step goals a screening profile has, and goals it lacks are listed as `unscreened_goals`. Screening effective draws are 500 (measured cost at 1,500 grammar draws: 12.0 s with none, 12.9 s at 300, 13.5 s at 500).
- **Plugins.** Round N−1's plugins load first and must load. A folded spec's plugin is registered only when that spec is checked and released when the spec is not accepted, so an operator-name collision excludes the spec and a spec using another folded spec's operators is excluded as an undeclared plugin. The run releases every operator it registered.
- **Replay inputs.** Non-primary-cell specs of both kinds are excluded. Round N−1's carried record programs are checked against the rich cache's documented columns as folded ones are. While Stream C is inactive, round N−1's `stream_c` section is carried unchanged.
- **Identity and inputs.** Probe signals are grouped by simulator as well as source, model, tag, and metric. A saved profile must match the bundle's round and, when Stream C trains and is profiled, the bundle's rich-cache manifest. The feedback export refuses summaries labelled as validation, reserve, or another round. `--verify` runs after the round's freeze too.
