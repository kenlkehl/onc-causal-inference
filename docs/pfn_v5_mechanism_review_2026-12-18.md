# What failed in the tabular PFN and what v5 changes

December 18, 2026 · Round 1 · binary, continuous and direct RMST

**Decision.** Training is paused. The [v5 library](../benchmarks/prior_rounds/library/unified_v5.json) is ready for a new training experiment. The measured improvements below concern the distribution of training problems. There are no trained v5 weights yet. The model experiments use a local copy of step 5,500 of the v4 run. I would use a matched pilot before another 45,000-step run.

## What was saved

The run used source `669ce42a7ddd` and the fixed v4 library. The [first audit](../reports/pfn_foundations_audit_2026-12-18.md) used step 5,200. This follow-up uses the last durable recovery point, step 5,500, including the optimizer. The log has 51 further updates with no corresponding saved weights. Those rows were retained separately from the resumable history.

The shared copy is `artifacts/SparseTabularCausalPFN_round01_unified_v4/`. The SHA-256 for `checkpoint.pt` is `4f81404c858ed840303050a0a7e98d2c927211d1d07d3d0c1829e434dd07cbcc`. The controller is disabled and the VM stopped. Resume experiments on the original source snapshot if needed. Start v5 in a new run directory. Do not relabel a v4 checkpoint as trained on v5.

## 1. The generation change produced different learning opportunities

I used the [same sample of 12,000 training draws](../scripts/compare_pfn_prior_coverage.py) as the original audit. Every compared draw had the same seed, width, context size and endpoint. The equations and generated patient values can change. I checked that v4 reproduced all 12,000 original seed, width, size, endpoint and effect-family labels. No losses from one generation process were attributed to the other.

| Observed combination in 12,000 studies | v4 | v5 |
|---|---:|---:|
| Single modifier outside both other equations | 621 | 989 |
| Two such modifiers acting jointly | 8 | **1,042** |
| Joint pairs in studies with at least 200 columns | 4 | 375 |
| Joint pairs with complete measurement and no extraction corruption | 2 | 391 |
| Complete pairs with ≥1,000 context patients and weak marginal correlations¹ | 1 | 180 |
| Joint pairs with substantial effects in both directions² | 1 | 148 |
| Three separate inputs in a single joint product | 36 | 324 |
| Any study with substantial effects in both directions² | 782 | 1,330 |
| Fully measured, identical nonempty assignment and prognosis supports³ | 625 | 1,793 |
| Measured confounded nulls with substantial positive / negative crude bias | 31 / 32 | 74 / 68 |
| Exact zero treatment laws | 1,735 | 1,735 |
| Randomized studies | 1,915 | 1,915 |
| Deliberately sparse studies in wide tables | 2,002 | 2,002 |
| Heavy missingness | 1,595 | 1,595 |
| Explicit unmeasured common cause | 1,973 | 1,707 |

¹ Both modifiers have absolute sample correlation below 0.10 with both observed treatment and factual outcome. This measures easy marginal clues, not all statistical dependence. Joint products include the variant with the linear projection removed. Direct support separation alone cannot guarantee independence.

² At least 10% of patients on each side beyond ±3 risk points, ±0.2 noise SDs or ±3% of the RMST horizon. The same scales define substantial expected crude bias under a null. These cutoffs are descriptive.

³ Excludes explicit hidden common causes, colliders, missingness and extraction errors. The increase in measured cases reduces the proportion with hidden causes from 16.4% to 14.2%. The 1,042 pairs span 532 binary, 272 continuous and 238 RMST studies. Only 25 of the 180 low-marginal-correlation studies also meet the two-sided criterion. Scarce intersections still warrant dedicated tests.

**Mechanism.** In the [common engine](../causal_programs/unified.py) I reserve variables before drawing assignment and baseline supports, including on constant and zero controls. This removes competition for the last available inputs. Reserved pairs and triples enter the treatment coefficient together. Independent core and distractor draws reduce the tendency for variable type alone to identify a parent. The measured adjustment condition uses separate random equations over the same predictors, with either direction of confounding. The [prior specification](unified_prior.md#checking-realized-coverage) explains the conditional probabilities and the limits on feasible supports.

The [unsealed development panel](../oci/tabular_pfn/unified_challenge.py) now varies coefficients, nonlinearities and modifier form, includes several binary columns with the same margins and masking law, and pairs the outcome noise and RMST parameters across treatment laws. At 2,000 columns, each of the original 25 audit seeds now has 501 nonconstant binary candidates, up from one. Compare both models using the same new panel. Its source hash changes. Sealed studies and their labels were left alone.

The panel samples treatment strengths for all three outcomes. For binary studies, it chooses a risk difference, relative risk or odds ratio with feasible population parameters. An extreme risk in one patient cannot shrink the whole study's treatment coefficient. This tests a restriction that remains in the training prior. In training, the common feasibility multiplier preserves exact structural roles and nulls, but it still ties effect size to the extremes of the sampled cohort. The new benchmark also retains some simplifications. Its risk-difference cases use narrower baseline risks than its odds-ratio cases. It cannot by itself establish robustness to arbitrary response shapes.

## 2. Where residual confounding enters the prediction

The [arm scale](../oci/longitudinal/model.py#L827) centers each binary histogram on the observed event rate of its own arm. Those crude rates differ under confounding. The [regression solver](../oci/tabular_pfn/model.py#L2473) first estimates adjusted outcomes. The [final head](../oci/tabular_pfn/model.py#L2518) translates each estimate to a logit offset from that arm's crude rate, gives the offset a width, adds a learned shift and combines the resulting logits with attention. The reported arm prediction is the mean over the probability grid.

The grid packs bins close to zero offset. With finite width, giving bins equal base weight assigns more probability mass near the crude rate. Even a histogram centered on the correctly adjusted logit can have the wrong mean. The inverse-logit transform also changes the mean of a spread-out distribution. This gives confounding a direct route back into the output. The [diagnostic](../scripts/pfn_mechanism_diagnostics.py) separately tests these effects by holding the fitted solver fixed and changing how the same scores are integrated.

**Exact binary controls.** Three balanced binary covariates, with one confounder. Event risks are exactly 25% or 50% within every stratum under both arms. Treatment probabilities are 20% or 80%. Reverse which stratum is more likely to be treated. Each number below is half the difference between those two predicted average effects, in percentage points. Truth is zero. The unadjusted difference by this definition is 15 points. No cell has sampling error.

| Context | Raw adjusted estimate | Histogram width only | Width with bin-spacing weights | Learned shift and width | Final including attention | Final with bin-spacing weights |
|---:|---:|---:|---:|---:|---:|---:|
| 1,280 | 0.65 | 2.29 | 0.73 | 2.29 | 3.96 | 2.87 |
| 2,560 | 0.41 | 1.86 | 0.50 | 1.86 | 2.32 | 1.34 |
| 7,680 | 0.22 | 1.36 | 0.31 | 1.37 | 1.36 | 0.65 |

Weighting by local bin spacing removes most of the extra bias introduced by width alone. There is an additional learned component, especially in smaller studies. Moving both grids to the pooled rate while leaving the original attention residual unchanged changes the 2,560-patient result to **−3.58 points**. The learned residual depends on how the outcomes were encoded.

A positive control explains why a simple inference patch is unsafe. With a true +12.5-point effect at 2,560 patients, the solver estimated +12.66 and +11.82 under opposite assignments. The final model gave +11.29 and +4.78. Spacing weights gave +10.10 and +5.43. There is substantial attenuation when the real effect opposes the crude association. A correction that helps the null can still hurt a real signal.

**Experiment to run next.** Compare a mean-preserving arm head with the current head and raw solver under identical training budgets. Center the initial predicted distribution so its probability-scale expectation equals the adjusted estimate, allow learned changes explicitly, and score the change in both bias and individual error under paired assignment shifts. The present histogram is trained as categorical masses. Simply adding quadrature weights to a trained model changes the prediction rule without retraining. No production inference rule was changed.

## 3. The selected interaction is effectively removed before regression

The model computes a residual association score for a candidate product. A [learned gate](../oci/tabular_pfn/model.py#L2217) uses four statistics and two 320-dimensional feature representations to set a multiplier `g` on that product. The ridge penalty on a coefficient for the original, unscaled product is then `lambda / g²`. In this checkpoint the smallest available treatment penalty was about 1.29. At the 0.001 floor this is **1.29 million**. The hard lower clamp also gives zero local derivative for logits that fall below it. Shared parameters could still change through other examples.

In twelve independent randomized binary studies per width, the true effect was +12 points when two indicators matched and −12 when they differed, with signs alternating across seeds. Each had 2,048 context patients. The correct pair was selected 12/12 times at both widths. Its mean absolute residual score was 6.54 at width three and 6.16 at width 500. The true pair was at the floor in 11/12 and 12/12 cases. Replacing the score descriptors with those corresponding to +15 or −15 while keeping the learned embeddings unchanged still left every wide target gate at 0.001. This localizes a failure in converting evidence into an effective coefficient. Insufficient training exposure is plausible but requires a matched retrain to establish.

**Gate intervention.** In a local forward hook, use the larger of the learned logit and `s × (abs(score) − sqrt(2 log(P × (P−1) / 0.05)))`. Apply this to every proposed pair without revealing the true pair. This is a sensitivity experiment. The score has no guaranteed null distribution and this rule provides no error-rate guarantee.

| Width | Broad opening, 12 seeds | Fresh seeds with steeper opening | Pair RMSE, original → steeper | Null RMSE, original → steeper | Single modifier RMSE, original → steeper |
|---|---|---|---:|---:|---:|
| 3 | 63.2% recovery | 54.7% recovery | 12.26 → 5.75 | 1.53 → 1.53 | 6.49 → 6.49 |
| 500 | 67.8% recovery | 49.1% recovery | 12.13 → 7.02 | 1.86 → 1.87 | 7.32 → 7.31 |

Recovery is the projected signal amplitude from the first audit. RMSE is in percentage points on the fresh seeds. The broad intervention (`s=2`) raised wide null error from 2.16 to 12.06 points. That motivated the steeper intervention (`s=8`) on new seeds. The two percentages use different samples. Compare each intervention with its paired unmodified model. A large number of distractor pairs can each contribute a small amount of noise.

**Experiment to run next.** Try a separately parameterized path from the residual statistic to the gate, with multiplicity adjustment and a smooth response that avoids a hard zero-gradient region. Compare v5 alone against v5 plus this change. Include weak effects, correlated predictors, heavy tails, missingness, observed and hidden confounding, continuous outcomes and RMST before enabling it generally. The solver still lacks an explicit three-way product basis. Neither the interaction experiment nor the arm experiment resolves target identification with hidden causes.

## Reproduce

The step-5,500 diagnostic outputs and the coverage comparison are saved locally as compressed JSONL under `artifacts/SparseTabularCausalPFN_round01_unified_v4/diagnostics/`.

From the repository root with the project's Python environment and a trusted local checkpoint, run the following commands. GPU diagnostics use one visible local device at a time. The CPU coverage comparison uses four workers by default.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=artifacts/SparseTabularCausalPFN_round01_unified_v4
python scripts/compare_pfn_prior_coverage.py > /tmp/coverage.jsonl
python scripts/pfn_mechanism_diagnostics.py "$run" arms > /tmp/arms.jsonl
python scripts/pfn_mechanism_diagnostics.py "$run" pairs > /tmp/pairs.jsonl
python scripts/pfn_mechanism_diagnostics.py "$run" pairs --first-seed 30 --steepness 8 > /tmp/steep.jsonl
```

Each arm entry contains the estimated average followed by the B subgroup difference. Pair rows include the pre- and post-intervention mean squared error and projected amplitude. For each width and treatment law, take a square root after averaging squared error over whole studies. Reuse of the diagnostic cases makes this development evidence.
