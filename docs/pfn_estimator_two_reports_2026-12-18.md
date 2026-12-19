# Can two imperfect reports correct confounding?

A chart can preserve a mistaken measurement perfectly. That can leave an apparent effect of [6.43 percentage points with no genuine effect](pfn_estimator_measurement_2026-12-18.md). Here I ask a different question. If two imperfect reports independently measure the same underlying state, can the study identify a better causal prediction without a single labeled example of that state?

This is a small **identification experiment**. It uses anonymous word collections as reports. The two sources are known. No measurements, extraction rules, patient labels, treatment roles or simulator probabilities are given to the estimator. The [study estimator](../scripts/estimator_lab/README.md) for real note strings does not rely on independence of different reports. This proposed correction has considerably stronger assumptions and remains separate.

## Experiment

Each study has one, two or three underlying binary characteristics. Each report gives one word per characteristic, drawn from two synonyms for the recorded state. It also contains eight unrelated pieces of information. Words arrive in random order. The two vocabularies are unrelated and are reassigned in each study. There is no natural syntax. This isolates measurement and discovery from language comprehension.

Each report has a 10% chance of getting each characteristic wrong. I tested independent errors, a higher error rate of 22%, copying all or half of the records and a case where treatment depends on what the **first report says**. A randomized treatment comparison in this experiment checks for introducing bias where none was present. Copying here repeats the error, even when the wording changes.

The reader builds separate vocabularies, learns correlated directions between reports on the same person and clusters the reports in each space. Directions must exceed a patient-shuffling control. It chooses how many clusters to keep by comparing how well the groups predict each other in a second subset of the study, with a penalty for more groups. The limit is 12 per stream. No outcome is involved in this stage.

The response estimators then receive the two cluster indices, prescribed treatment and factual response. For each new patient they receive only the indices. The quantity scored is the expected effect conditional on both noisy reports. Even the best possible predictor of this quantity can be wrong for a person with a different underlying state than suggested by the record.

* **Reported** fits outcomes directly in each arm by category pair, shrinking sparse cells toward that arm's mean.
* **Matrix** estimates a correction for latent measurement error with a regularized matrix inverse.
* **Latent** fits a joint model with a small number of unobserved classes. It imposes nonnegative probabilities and gives an estimate for each class. For a new patient it averages those predictions according to how compatible the two reports are with each class. The class weights for new patients exclude treatment and response.

There are 64 draws for each context size and number of characteristics. The observation conditions, outcomes and treatment-effect laws within a draw share patients and random numbers. Each study has 2,048 new patients. Null, constant and varying effects are tested. In varying studies the response depends on the product of all the underlying signs. Assignment and prognosis depend on the first sign in the main observational condition. Mean outcomes, effect magnitudes and treatment propensities vary. Survival uses a mixture of earlier and later events with state-dependent and arm-dependent loss to follow-up. The estimand is time alive through visit six.

## Results

With independent measurements and treatment choice driven by the underlying state, the latent model substantially reduced error. **Copying erased most or all of the advantage.** Which sources contributed to the treatment decision also mattered.

First consider one hidden characteristic, a binary outcome, 20,000 patients in context and zero treatment effect. These are mean predicted effects in percentage points across 64 draws. They should be zero.

| Scenario | Reported | Matrix | Latent |
|---|---:|---:|---:|
| Independent errors, 10% | +3.59 | +0.10 | +0.08 |
| Independent errors, 22% | +8.57 | +0.13 | +0.02 |
| Second report copies the first half the time | +5.31 | +4.21 | +4.19 |
| Second report always copies | +6.57 | +6.56 | +6.55 |
| Clinician acts on first report alone | +0.14 | −4.41 | −1.34 |
| Randomized treatment | +0.03 | +0.02 | +0.02 |

Now pool one, two and three characteristics and all three response laws with equal weight. In the following table the two reports have independent errors of 10% and the prescriber acts on the underlying state. Each entry gives the RMSE of direct adjustment followed by the latent model. Binary units are percentage points, continuous units are noise standard deviations and restricted mean survival time (RMST) units are percentages of the horizon. Arm error pools both arms before taking the root.

| Outcome | Context | Average effect | Patient effect given reports | Arm predictions | Patient RMSE ratio, 95% interval |
|---|---:|---:|---:|---:|---:|
| Binary | 4,096 | 4.04 → 1.79 | 9.19 → 4.25 | 5.89 → 3.15 | .46 [.45, .47] |
| Binary | 20,000 | 3.38 → 0.77 | 6.86 → 1.87 | 3.94 → 1.41 | .27 [.27, .28] |
| Continuous | 4,096 | .154 → .038 | .285 → .092 | .169 → .073 | .32 [.31, .33] |
| Continuous | 20,000 | .133 → .018 | .245 → .044 | .132 → .036 | .18 [.18, .19] |
| RMST | 4,096 | 2.26 → 1.35 | 6.26 → 3.21 | 4.17 → 2.30 | .51 [.50, .53] |
| RMST | 20,000 | 1.83 → 0.58 | 4.15 → 1.43 | 2.54 → 1.03 | .34 [.33, .35] |

Intervals use 4,000 paired bootstrap draws of whole seed groups. They quantify simulation variation under these specific conditions. The matrix procedure was less precise. With 20,000 patients its average and patient effect errors for binary outcomes were 0.81 and 4.29 points. With 4,096 it had **higher** patient RMST error than direct adjustment, 6.42 versus 6.26.

The distinction between patient targets matters. At 20,000 patients, binary effect error of the latent model rose from 1.87 to 4.78 points when compared with the effect given the hidden state. A real clinical record generally leaves some uncertainty about that state.

The simulated measurement problem is particularly favorable. In the independent 10% case at 20,000 patients, the grouping procedure selected the correct number of categories for every draw at all three dimensions. It also did so when the second report always copied the first, even though adjustment failed. Discovering how many categories are documented provides little evidence of their fidelity.


## Why this can be identified

This is a finite-state illustration related to [causal inference with proxy measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC7746017/) and [proximal inference with text](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f53a37f820d5be5930415d964f4a0187-Abstract-Conference.html). The derivation below uses the stronger assumptions of this particular experiment.

Suppose there are $K$ possible underlying states $Z$. Write $F_{iz}=P(L=i\mid Z=z)$ and $G_{jz}=P(R=j\mid Z=z)$ for the two report categories. The assumptions are as follows.

1. The states suffice for exchangeability. Treatment is well-defined, outcomes are consistent, and both treatment arms have positive probability in every state.
2. Conditional on the state, the reports are independent of each other, treatment and potential responses. More precisely their conditional joint distribution given all these variables factors as $F_{iz}G_{jz}$.
3. Both $F$ and $G$ have full column rank $K$, all states have positive probability and the measurement process is stable in new patients. It is sufficient to have an adequate representation in each stream. The words do not need to have the same meanings across streams.

Use diagonal matrices $D$ of state probabilities, $D_a$ of joint state and treatment probabilities, and $B_a$ of the true mean potential outcomes in each state. The observable joint distributions and outcome sums are

$$
 M=FDG^\top,\qquad M_a=FD_aG^\top,\qquad
 (C_a)_{ij}=E[1\{A=a,L=i,R=j\}Y],\quad C_a=FD_aB_aG^\top.
$$

The Moore–Penrose inverse satisfies $G^\top M_a^+ F=D_a^{-1}$. To see this, multiply $M_a M_a^+ M_a=M_a$ by left and right inverses of $F$ and $G^\top$, then cancel the invertible diagonal factors. Since diagonal matrices commute, both products identify the same matrix.

$$
 C_a M_a^+ M=M M_a^+ C_a=FDB_aG^\top=T_a.
$$

Its $(i,j)$ entry is $E[1\{L=i,R=j\}Y(a)]$. Dividing by $M_{ij}$ where positive recovers the arm mean **conditional on both reports**. Summing all entries recovers the population arm mean. Take differences for effects. This calculation requires neither the state labels nor the measurement error rates.

For **discrete survival**, let $R_{a,t}$ be the matrix of people at risk immediately before visit $t$ and $N_{a,t}$ the matrix of events then, both by report pair and arm. Under independent censoring conditional on state and arm, adequate risk-set support, and the same measurement independence for follow-up, these matrices have the forms $F D_{a,t} G^\top$ and $F D_{a,t} \Lambda_{a,t} G^\top$ where $\Lambda_{a,t}$ contains event hazards. At ties count events first. The latent diagonal at risk includes the probability of remaining uncensored.

Start with $S=M$. At each visit update

$$
 S\ \leftarrow\ S-\tfrac12(N_{a,t}R_{a,t}^+ S+S R_{a,t}^+N_{a,t}).
$$

The same multiplication proves inductively that the diagonal inside $S$ acquires a factor $1-\lambda_{a,t}(z)$ at each visit. It contains survival free of censoring. Integrating this matrix over time and dividing cellwise by $M$ gives restricted means conditional on the reports. This argument permits different event patterns in each arm. [Proximal survival analysis](https://academic.oup.com/jrsssb/article/86/5/1414/7674899) addresses broader settings with different assumptions.

## Why fitting is difficult

The calculation holds for exact distributions. Two nearly indistinguishable states make the inverse unstable. The experiment damps small singular values, centers the moment calculation at the arm mean or hazard, shrinks sparse cells and bounds binary and survival predictions. Those choices can introduce bias. The class alternative fits the three observed variables consisting of each report and the joint treatment–response category by expectation maximization. It uses quantile groups for continuous responses and the recorded follow-up time and status for survival. For arm means it returns to the original responses with the fitted class weights. For survival it uses a weighted product-limit estimate in each class. The fitted number of categories can be wrong, the factorization can be misspecified, and local optima are possible.

Copied errors directly violate the second assumption. Two highly consistent documents can reflect perfect copying or excellent independent measurements. Agreement is insufficient evidence for a correction. Separate reporting systems can share an upstream source, and clinicians can choose treatment using what one report says. Independent acquisition would need a substantive justification before applying a procedure like this.



## If treatment choice uses what a report says

A physician can choose treatment using a report even if that report is wrong. A second source might have been unavailable at the decision. For that setting there is a different identification result.

Let treatment depend on state $Z$ and the first report $L$. Assume conditional on $Z$ the second report $R$ is independent of the first, treatment, and potential outcomes. Assume the distribution of potential outcomes given state has no remaining dependence on reports or treatment. Require positivity and the relevant ranks. The state and prevalence conditional on treatment can then change the **left** factor, so now

$$
 M=F D G^\top,\quad M_a=F_a D_a G^\top,\quad C_a=F_a D_a B_a G^\top .
$$

Because the right factor stays fixed, $M M_a^+ C_a=F D B_a G^\top$ is still correct. The reverse product need not be. The same argument permits censoring to depend on the first report, arm and state if event hazards still depend only on state and arm. Retain only $S R_{a,t}^+N_{a,t}$ as the event loss. The first report can have a different distribution in every observed risk set. The clinical order of information matters for this argument. A post-treatment report is unsuitable even if the physician never saw it.

### An exact ambiguity of 23 percentage points

Can an arbitrarily large dataset tell us which report satisfies the assumption? Here is a case in which **all observed data have exactly the same probabilities** under two competing explanations. This calculation uses deliberately large differences to make the logic transparent.

Let two unobserved binary indices be $i$ and $j$. Set

$$
 W_0=\begin{pmatrix}0.32&0\\0&0.18\end{pmatrix},\quad
 W_1=\begin{pmatrix}0&0.09\\0.41&0\end{pmatrix},\quad
 F=\begin{pmatrix}0.84&0.16\\0.16&0.84\end{pmatrix},\quad
 G=\begin{pmatrix}0.78&0.22\\0.22&0.78\end{pmatrix}.
$$

Write $W=W_0+W_1$, $m=(0.25,0.75)$ and use indices 0 and 1. Both worlds draw the reports **before** assigning treatment.

* **Treatment may use the right report.** The hidden state is $i$. Draw $(i,L=l,R=r)$ with probability $F_{li}(WG^\top)_{ir}$, then choose arm $a$ with probability $(W_aG^\top)_{ir}/(WG^\top)_{ir}$. Either treatment gives mean outcome $m_i$. The average effect is zero.
* **Treatment may use the left report.** The hidden state is $j$. Draw $(j,L=l,R=r)$ with probability $(FW)_{lj}G_{rj}$, then choose arm $a$ with probability $(FW_a)_{lj}/(FW)_{lj}$. Mean outcome is $m_j$ on control and $m_{1-j}$ on treatment. State probabilities are 0.73 and 0.27. The average effect is $0.73(0.5)-0.27(0.5)=0.23$.

All conditional assignment probabilities are strictly between zero and one. The observable joint probability matrix in arm $a$ is $F W_a G^\top$ in both worlds. For positive outcomes the first world gives $F\operatorname{diag}(m)W_aG^\top$. The second gives the same expression because $W_0$ is diagonal and $W_1$ is antidiagonal. Subtraction gives identical probabilities of negative outcomes as well. Thus any estimator using only these patients has worst-case average-effect RMSE of at least 11.5 percentage points across the two worlds. Both report streams can be embedded into arbitrarily rich text with the same conditional rendering process in each world. The ambiguity remains.

The [example](../scripts/estimator_lab/decision_worlds.py) checks all 16 probabilities, positivity and both matrix estimates. It illustrates why recorded provenance and what was available at the treatment decision can change the scientific interpretation of a prediction.

### What happens when the physician uses a report

I repeated the simulations with 64 new draws and varied how treatment is chosen. The treatment probability and the censoring rate depend on a weighted combination of the first report and the underlying state. No fitted method is given the weight. These are signed errors of the average effect in percentage points for the binary null with one characteristic and 20,000 context patients.

| Weight given to first report | Direct adjustment | Assume neither used | Allow first | Allow second |
|---|---:|---:|---:|---:|
| None | +3.53 | +0.05 | −0.03 | +0.14 |
| Half | +1.86 | −2.21 | −0.01 | −4.40 |
| All | +0.07 | −4.40 | +0.04 | −8.83 |
| Half, and second copies first half the time | +2.73 | +1.29 | +2.10 | +0.47 |

Correct orientation worked across the three assignment rules with independently acquired measurements. Incorrect orientation produced an apparent treatment effect of nearly nine percentage points in one of those same experiments. The last row violates independence. The small average error of the last column in this row is especially deceptive. Its patient-level RMSE was 5.12 points, compared with 2.75 when allowing the first report.

Here are RMSEs when the first report has half the weight, reports are independent given state and there are 20,000 patients in context. Each cell compares direct adjustment with allowing the first report. All three response laws receive equal weight. The last column pools squared errors in the two arm means.

| Outcome | Characteristics | Average effect | Patient effect | Arm predictions |
|---|---:|---:|---:|---:|
| Binary | 1 | 1.92 → 0.78 | 3.61 → 1.78 | 2.04 → 1.24 |
| Binary | 3 | 2.07 → 0.77 | 6.38 → 6.55 | 4.25 → 4.59 |
| Continuous | 1 | .071 → .020 | .130 → .043 | .071 → .029 |
| Continuous | 3 | .081 → .021 | .180 → .157 | .112 → .109 |
| RMST | 1 | 1.11 → 0.59 | 2.03 → 1.34 | 1.20 → 0.93 |
| RMST | 3 | 1.21 → 0.63 | 4.53 → 4.91 | 3.11 → 3.47 |

When three characteristics matter, average effects improve even when patient effects get worse. An inversion that recovers a total over the whole population can be very noisy in a rare pair of categories. This is one reason to measure the arm means, patient effects and average effects separately.

**For a real study** I would retain the time of collection, clinical source, provenance of copied material, and whether each source was available to the prescriber. I would use the calculations here as a sensitivity analysis, conditional on a plausible account of those sources. Neither the direction nor the independence assumption is identifiable in general from text similarity. These procedures stay out of the default model.

## Reproduction


The [inference code](../scripts/estimator_lab/two_views.py) and [data-generating and scoring code](../scripts/estimator_lab/proxy_study.py) are separate. The initial software checks used seeds 0 through 2. The comparison uses 1,000 through 1,063. Run from the repository root into a fresh directory.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.proxy_study 0 --out lab/reports
python -m pytest -q tests/test_estimator_two_views.py
~~~

The second experiment uses seeds 2,000 through 2,063. Aggregate the results as follows.

~~~bash
python -m scripts.estimator_lab.decision_study 0
python -m scripts.estimator_lab.measurement_report lab/tables --reports lab/reports
python -m scripts.estimator_lab.decision_study 0 --summary lab/tables
python -m scripts.estimator_lab.decision_worlds
~~~
