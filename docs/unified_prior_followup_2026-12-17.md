# Unified prior follow-up review, December 17, 2026

Reviewed Gemini's findings against `930aa5c`. The active [training preset](unified_prior.md)
uses the experimental fixed v4 prior. Training starts from scratch because the
study generator has changed. The optional teacher stays off. A new training
run does not establish that this prior outperforms the historical control.

## Training and measurement

- **F-1, F-10**. Assignment with no observed or hidden treatment parent
  counts as randomized. The teacher records the initial randomization draw
  separately. If a term repeatedly cancels, the generator draws unequal
  linear weights across its support and measures sensitivity again.
- **F-2, L-1**. Access, utilization, severity and documentation flags are
  available when drawing equations. A collider needs room for a measured
  column. The same missingness law covers core and added measurements.
  Structural labels stay in `roles`. For measurement substitutes the
  separate `role_targets` value of −1 excludes supervision in all three
  role and screening heads. Hints require variation in the visible context.
- **F-5, L-2, L-5**. Stage 3 stores precision and identifies the monitored
  mechanism. Standalone evaluation also scores the built-in Stream B
  control. The in-loop monitor runs only the selected mechanism. The
  episode worker leaves hint sampling to the context-aware caller.
  Rare-rate anchors require the newer checkpoint format.
- **F-6, F-7, F-11**. A context mean exceeding 1,000 SD in magnitude is
  subtracted before float32 conversion. Record-only RMST conversion
  retains a censoring score from observed measurements. Explicit visible
  feeds take precedence. Evaluation separates a constant structural
  coefficient from constant benefit on the prediction scale.

## Optional teacher and benchmark

- **F-4, F-12, L-3**. Matched narrow and padded studies share marginal
  families, binary thresholds and masking. Feedback checks both treatment
  arms, varies RMST censoring, caps context at the training limit and
  assigns wide studies across workers. Reward baselines use other windows
  of the same size when possible. Tests cover endpoint-specific credit,
  the natural gradient, recovery from the probability floor, the joint
  KL budget and bitwise continuation from a partial window.
- **F-3**. The frozen novelty score measures live structural inputs and
  nonlinear families. A finite public perturbation panel can miss rare
  branches. Unrepresented live operations, including plugins, and
  unsupported links are flagged separately. No unused table width
  contributes to the score.
- **F-8, L-4, L-6**. Profile validation handles corrupt and legacy files,
  uses the library round and loads the training design and paraphrase
  banks when available. Mixed generator families require a matched panel.
  Decisions check the model, seed, training budget, reference measurement
  settings, complete paired rows and recomputed summaries. The screen
  requires no regression in CATE RMSE, arm RMSE or spurious effect SD
  in any of 12 cells. Calibration slopes and seed-block intervals remain
  descriptive. The [comparison recipe](unified_prior.md#compare-candidates)
  uses `SparseTabularCausalPFN_round01_control`.
- **F-9**. The default names continue to identify the active experimental
  candidate. Promotion still requires the complete matched comparison.
  The checks here use generated fixtures and development seeds.

## Checks

The [audit command](unified_prior.md#keeping-meaningful-signal) used seed
73819001, 2,000 studies with 80 context and 128 query patients each, and
4,000 additional single-column draws. All 328 constant-propensity studies
were marked randomized, including 40 reclassified after the support draw.
All 1,672 observational studies had varying propensities. No context had
an empty arm or a constant binary outcome. Every labeled parent passed
the permutation check. The single complete binary predictor probe found
500 distinct pairs of subgroup mean treatment effects among 507 nonzero-effect
draws, rounded to 0.1 percentage point.

| Requested minimum variation | Studies targeted | Below target |
|---|---:|---:|
| Treatment propensity | 1,387 | 85 |
| Baseline outcome | 1,506 | 60 |
| Treatment effect | 1,463 | 77 |

Of the 85 propensity misses, 49 were from low or high treatment-rate
bands. These targets guide bounded retries. The generator keeps the last
best attainable draw to preserve coverage. These measurements describe
the simulator. Predictive accuracy requires a separate evaluation.
