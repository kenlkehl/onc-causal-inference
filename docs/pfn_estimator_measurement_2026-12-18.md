# A treatment can appear beneficial even with perfect outcome calibration

**One noisy baseline measurement can leave the treatment comparison biased by 6.43 percentage points.** This example has no treatment effect, no missing outcomes, and overlap everywhere. The outcome predictor is perfect for the conditional risks observable in each arm. The bias persists with an infinite sample. These are calculated examples, independent of any model's test scores.

## A study with a hidden prognostic state

Half the patients have a binary trait $Z=1$ and half have $Z=-1$. At baseline, one group has a 65% chance of the event and the other has a 35% chance. The probabilities are identical under both treatments. Patients with the higher baseline risk receive treatment 1 with probability 75%. The others receive it with probability 25%.

Each mention of the trait in the history has a 10% chance of being wrong. An ideal text reader recovers exactly what the record says. Consider a patient with a single positive mention. Among those with that record and treatment 1, 96.43% truly have the trait. Among those with the same record and treatment 0, only 75% do. Treatment assignment conveys information about prognosis beyond the recorded evidence.

| Risk among patients with a positive mention | Probability |
|---|---:|
| Observed on treatment 1 | 63.93% |
| Observed on treatment 0 | 57.50% |
| If all such patients received treatment 1 | 62.00% |
| If all such patients received treatment 0 | 62.00% |

The factual risk difference is +6.43 percentage points. The causal difference is zero. Here a positive difference means an increase in the probability of the endpoint. For patients with one negative mention the offset is the same.

## Multiple observations and copied text

In this table a fraction of charts are exact copies after the first mention. The rest contain independent observations conditional on the true state. The fraction is unknown to the predictor. Even a perfect factual model can infer spurious treatment heterogeneity because the amount of residual confounding depends on the patient's history.

| Mentions | Fraction copied | Apparent average effect | SD of apparent effects | Patient effect RMSE | Arm RMSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0% | 6.43 | 0.00 | 6.43 | 3.46 |
| 2 | 0% | 3.48 | 5.40 | 6.42 | 3.22 |
| 3 | 0% | 1.82 | 2.81 | 3.34 | 1.80 |
| 5 | 0% | 0.56 | 1.74 | 1.83 | 0.99 |
| 5 | 50% | 3.75 | 1.67 | 4.11 | 2.24 |
| 5 | 100% | 6.43 | 0.00 | 6.43 | 3.46 |

All outcome columns are in percentage points. The arm RMSE compares each factual prediction against the true intervention risk given the available history and weights the two arms equally. Two independent mentions lower average bias, yet the patient error barely falls. For the 18% of patients whose two mentions disagree, neither state is more likely until one sees the treatment. The resulting apparent difference is 15 points.

## What is identifiable

Write $H$ for the patient history or for a learned summary. Suppose the pretreatment state $Z$ would suffice for causal adjustment together with $H$. Let $e=P(A=1\mid Z,H)$ and $m_a=E[Y(a)\mid Z,H]$. Under consistency and that adjustment assumption the observed difference in risks or means at $H$ equals

$$
 E[m_1-m_0\mid H]
 +\frac{\operatorname{Cov}(m_1,e\mid H)}{E[e\mid H]}
 +\frac{\operatorname{Cov}(m_0,e\mid H)}{1-E[e\mid H]}.
$$

This follows by expanding $E[m_1 e\mid H]/E[e\mid H]$ for the treated and the corresponding expression using $1-e$ for controls. The final two terms are residual confounding. In the example $m_1=m_0=0.5+\beta Z$ and $e=0.5+\gamma Z$, with $\beta=0.15,\gamma=0.25$. Writing $u=E[Z\mid H]$, the bias becomes

$$
 \frac{4\beta\gamma(1-u^2)}{1-4\gamma^2u^2}.
$$

It vanishes with perfect measurement, randomized treatment, or an absence of prognostic effect. The general identity also shows why choosing a representation solely for evidence of treatment interaction can discard important adjustment information.

Now construct a different world. Draw the same histories from exactly the same distribution. Assign treatment with the same probability conditional on the history. Independently of that draw, generate each potential outcome with the conditional probability **observed** in that arm in the first world. The joint law of histories, treatment and observed outcome is unchanged. In the new world the 6.43-point difference for a single mention is causal.

Every estimator with access only to those observations has the same sampling distribution in both worlds. Its worst-case RMSE for the average effect across the two worlds is at least half their separation, or **3.21 percentage points**, by the triangle inequality. Factual calibration, balancing observed variables, and additional patients from the same observational source cannot distinguish them.

## Implications for evaluating a text model

* Test whether the learned representation preserves features relevant to treatment choice and prognosis, even when the treatment effect is constant.
* Preserve the source and timing of evidence. Copied assertions can be useful for retrieval while conveying little new information about the underlying state. The current reader does not establish independent provenance.
* Keep distinct measures of calibration against observed outcomes and calibration of the two intervention means on simulations. If randomized validation data exist, the observed outcomes under each assigned treatment can support calibration checks in the corresponding population.
* Report stratified results where records are thin or contradictory. The number of notes alone is an inadequate measure of how well a trait is known.

[Exact calculation](../scripts/estimator_lab/measurement.py) enumerates the joint probabilities, checks the equality of the two factual laws, and verifies the covariance formula. Run `python -m scripts.estimator_lab.measurement lab/measurement.csv` with a fresh output path.
