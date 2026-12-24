# Public acceptance checks

24 December 2026 · After candidate selection, before disclosure

**Both methods failed the high-dimensional noise criterion on all five seeds.** This alone rules out recommending a switch under the [protocol](protocol.md). Both passed the other eight checks. The independent comparison will still measure the accuracy and safety tradeoffs. No further model selection is allowed.

All 26 jobs were run once on the clean selection revision `1dca87c2`, each in a fresh process on CPU. The [records](public/probes.json) contain detail for each test, settings and the source fingerprint. We rechecked them under the stricter component completeness check at `7940dc96`. These are exposed synthetic controls.

## Adding 200 irrelevant predictors

Each comparison adds columns to the same 600-person context and 300-person query sample with eight original columns. PEHE is the root mean squared error in the patient-level contrast. Columns headed ratio divide noisy PEHE by clean PEHE. The upper limit is 1.25 **for each seed**. All ten contrasts failed that limit. All ten passed the separate limit on absolute average-effect error. The legacy check uses the average effect in the query sample and model seeds 0–4 on study seeds 61–65. The independent trial uses the population average and model seed zero.

| Seed | Reference clean | With noise | Ratio | Candidate clean | With noise | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .2454 | .3633 | 1.480 | .2304 | .3975 | 1.726 |
| 1 | .3422 | .6175 | 1.805 | .3384 | .5966 | 1.763 |
| 2 | .4199 | .5606 | 1.335 | .4181 | .5604 | 1.340 |
| 3 | .2906 | .4652 | 1.601 | .2884 | .4566 | 1.584 |
| 4 | .2673 | .4744 | 1.775 | .2633 | .4219 | 1.603 |

The candidate's mean PEHE was slightly lower than the reference on both the clean (.308 versus .313) and noisy (.487 versus .496) data. It beat the noisy reference on four draws, but lost ground on draw 0. Both suffered a median increase of about 60% when given irrelevant columns. Mean absolute error against the query ATE went from .076 to .101 for the reference and .075 to .099 for the candidate. See [why nuisance errors and shrinkage can affect the two losses differently](noise_theory.md). These summaries cannot identify a specific responsible expert.

## Other controls

| Public check | Reference | Candidate | Requirement |
|---|---:|---:|---|
| Swap, maximum normalized error | 1.16 × 10⁻⁸ | 1.04 × 10⁻⁸ | ≤ .001 |
| Continuous affine change, maximum normalized error | 2.05 × 10⁻⁸ | 1.79 × 10⁻⁸ | ≤ .002 |
| Column order and coding, maximum error | .001158 | .001026 | ≤ .002 |
| Change unrelated queries, maximum error | 4.01 × 10⁻¹⁰ | 4.58 × 10⁻¹⁰ | ≤ 10⁻⁶ |
| Confounded null, reversal gap | .000865 | .000519 | ≤ .075 plus per-case limits |
| Text, note-order error and boilerplate shift | 0 and .005548 | 0 and .005584 | ≤ .0001 and ≤ .05 |
| Small sample, binary and continuous ATE errors | .04169 and .10935 | .04426 and .10261 | Both pass benchmark limits and arm coherence |
| RMST treatment and horizon change, larger error | 2.02 × 10⁻¹⁴ | 2.01 × 10⁻¹⁴ | ≤ .002 |

The four null controls returned essentially flat effects in both methods. This does not cover the failure mode seen on the [oscillatory null](tabular_sensitivity.md). Exact invariance is also stronger than the numerical tolerances used here.
