# Can we predict who benefits without pretraining a neural network?

**Yes, in some simulated studies.** A statistical algorithm fitted separately to each study caught a large false treatment benefit that several neural models missed. When there really were patients who benefited and others who were harmed, it could sometimes tell them apart. On our harder simulations with binary outcomes, it did about as well giving everyone the same estimate.

For structured data, I would keep this algorithm as a candidate in its own right. Before spending more on pretraining the foundation model, I would want to see what it adds to this comparison. This study used synthetic tables, so it leaves open the value of pretraining on clinical text.

## What does the algorithm do?

Suppose we have records of patients who received one of two treatments. We want to estimate how much each new patient would gain from choosing one treatment over the other.

1. **Account for who received which treatment.** The algorithm looks for patterns that predict treatment choice and prognosis. It checks pairs of characteristics, even when each looks unimportant on its own. It fits these models on part of the study and uses them to predict what to expect for patients left out of that fit. It rotates through the study so every patient gets such a prediction.
2. **Look for differences in benefit.** After accounting for treatment selection and prognosis, the algorithm asks whether the treatment comparison changes across patients. It considers single characteristics, pairs and a common effect for everyone. It averages these possibilities, giving more weight to those better supported by the study. Searching more pairs raises the evidence needed for any one pair to matter.

The PFN, our pretrained foundation model, also uses regression and interaction searches. It has learned from many simulated studies how to select variables, how strongly to shrink estimates and how to adjust its predictions. The explicit algorithm uses statistical rules for those decisions. Both see only each patient’s observed treatment and factual outcome when analyzing a study. The simulator lets us check their answers afterward.

## A combination of two features can create a convincing false benefit

In one experiment the treatment did nothing. Two binary characteristics together identified patients with a better prognosis. The treatment was also prescribed more often to those patients. Neither characteristic by itself identified the group.

Here is the population arithmetic, scaled to 2,000 patients. These are expected counts. Higher response rates are better.

| Prognosis | Responses on new treatment | Responses on usual care |
|---|---:|---:|
| Better | 452 of 800 (56.5%) | 113 of 200 (56.5%) |
| Worse | 59 of 200 (29.5%) | 236 of 800 (29.5%) |
| **Overall** | **511 of 1,000 (51.1%)** | **349 of 1,000 (34.9%)** |

The apparent **16.2 percentage point advantage** comes entirely from differences between the groups of patients who received each treatment. A model that misses the combination can make a serious mistake even if it predicts other aspects of prognosis well.

Across 12 sampled studies with 2,048 patients and 500 variables each, the explicit method estimated a benefit of **1.1 points** on average. The plain neural network fitted to each study estimated **16.9 points**. In 48 additional studies the explicit method’s average estimate was **0.6 points**. The important step was finding the pair during adjustment. Letting the model look for differences in benefit came too late to repair a missed confounder.

## The same treatment effect can leave two different clues

In a second experiment, treatment really helped one group by 12 points and harmed the other by 12. We changed the response rates while keeping those benefits and harms identical.

| Pattern | Group A, usual → new | Group B, usual → new |
|---|---:|---:|
| Only the new treatment varies by group | 38% → 50% | 38% → 26% |
| Both treatments vary by group | 32% → 44% | 44% → 32% |

In the first row, pooling the two groups on usual care gives a more precise comparison. In the second, pooling would hide an important difference. The algorithm has to decide how plausible each pattern is from noisy data, while searching 124,750 possible pairs of variables.

The modified PFN did well on the first pattern. We gave the explicit algorithm the same opportunity to recognize a signal confined to one treatment. We changed only the weights it gave the possible pairs. We then tested it on 48 new simulated populations.

| Average size of prediction errors | Original rule | Rule favoring one treatment | Rule allowing both patterns |
|---|---:|---:|---:|
| Only new treatment varies | 8.0 | **3.4** | 3.5 |
| Both treatments vary | **8.1** | 9.7 | 8.2 |

Errors are root mean square errors in percentage points. Smaller is better. The rule allowing both patterns kept most of the improvement at a small cost in the second row. **We could reproduce the PFN’s advantage on the original example with a statistical rule alone.** This particular experiment gives us a reason to keep the rule. It gives little evidence that the rule requires pretraining.

## When is a patient-specific estimate actually useful?

We scored how well the algorithm predicted that a patient would benefit **more or less than the study average**, and by how much. Predicting one common effect for everyone gets a score of 0%. Perfect predictions of those differences get 100%. Negative scores mean that the individual adjustments made predictions worse.

| Study design | Binary outcome | Continuous outcome | Survival time |
|---|---:|---:|---:|
| Randomized, benefit changes sign, 1,280 patients | 15% | 61% | 41% |
| Same studies expanded to 5,000 patients | 42% | 68% | 59% |
| More varied studies, 1,280 patients | −1% | 10% | 15% |

These percentages measure the reduction in squared prediction error for differences between patients. They say nothing about how many patients benefited from treatment. Survival time means expected time alive up to a specified horizon, also called restricted mean survival time or RMST.

The first two rows use the same 24 populations and the same patients for evaluation. Here, more data helped. The last row uses 24 different populations with a mix of randomized and observational assignments, sometimes very unequal treatment groups, and effects ranging from zero to substantial variation. All three rows include missing data. The final row changes several things at once, so we cannot single out one reason for the decline. These results use the original explicit algorithm. The new weighting rule has only been tested on the simpler binary examples.

## What I would do next

**Keep a good study-wide estimate as the fallback.** In the more varied binary studies the explicit method’s overall error was 5.75 points with personalization and 5.76 with one estimated effect per study. I would need a reproducible advantage over that common estimate before trusting the individual adjustments.

**Judge the PFN on two separate questions.** Can it reduce bias in the average treatment comparison? Can it then improve estimates of who benefits more or less? A model can succeed at one and fail at the other. I would test both against the explicit method on independently designed studies, especially ones in which the relationship between the two treatment response rates differs from our simulations.

The experiments do not establish that either method can recover effects from real medical records. Important reasons for treatment choice may be unrecorded. Some kinds of patients may almost never receive one of the treatments. Survival follow-up can end for reasons related to prognosis. The modeled adjustment cannot guarantee a solution to those problems.

[Detailed results and uncertainty](pfn_estimator_technical_2026-12-18.md) · [How the explicit comparison was run](pfn_estimator_classical_design_2026-12-18.md) · [Why the neural networks missed some interactions](pfn_r_learner_theory_2026-12-18.md)
