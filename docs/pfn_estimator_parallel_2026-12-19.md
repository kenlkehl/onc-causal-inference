# Learning repeatable patient differences from separate randomized trials

Can a sequence model learn what is worth measuring in a clinical history without a list of clinical concepts? This experiment uses similarities between the responses of patients **across different trials**. It gives the text encoder a target that reflects many outcomes at once and deliberately puts less emphasis on which trial is being predicted.

All records are synthetic. We can assign an auxiliary patient to one arm in each of thousands of different simulated studies. It would be unrealistic to expect the same observations on a person in a clinical database. The repeated trials are needed only to train this version of the text reader. A new study still supplies one treatment and one observed response per context patient.

### What is identifiable

In trial $j$ let $Y_j$ be the observed outcome after an affine transformation determined on separate reference patients. For a fair independent assignment $A_j$, the conditional means given the underlying pretreatment state $U$ satisfy

$$
E[Y_j\mid U]=\frac{\mu_{1j}(U)+\mu_{0j}(U)}{2},\qquad
E[(2A_j-1)Y_j\mid U]=\frac{\mu_{1j}(U)-\mu_{0j}(U)}{2}.
$$

Divide the trials into two panels. Each trial, with both of its working responses, belongs to exactly one panel. Call the resulting vectors $X$ and $Y$. Conditional on the underlying state and the realized trial definitions, assignments and response noise are independent across panels. This gives a useful identity within a patient population,

$$
\operatorname{Cov}(X,Y)
=\operatorname{Cov}\{E(X\mid U), E(Y\mid U)\}.
$$

This is the law of total covariance with a zero conditional cross-covariance. The construction does not require a second outcome for either treatment in any one trial. The shared directions can represent a mix of prognosis, treatment modification and documentation patterns. They need not coincide with familiar clinical measurements or even be observable in the notes. The identity is a population statement conditional on the chosen studies. Finite samples can still bias the estimated loadings.

### Scoring the same patient in two ways

For each side, subtract within-cohort means fitted on training patients. Call the covariance estimates $S_{xx},S_{xy},S_{yy}$. Fit regularized canonical correlation analysis using $\lambda=.45$. Each pair of projection vectors $a,b$ maximizes

$$
a^\top S_{xy}b,\qquad a^\top(S_{xx}+\lambda I)a=b^\top(S_{yy}+\lambda I)b=1
$$

subject to orthogonality to earlier directions in the corresponding regularized metrics. A [Cholesky decomposition and eigenvalue problem](../oci/learned_axes/parallel.py) solve this optimization. The training target for a patient is $Xa+Yb$ scaled to unit root mean square over training patients. Orthogonality across different tasks is a computational convenience. The final readout can still use the [correlated dictionary](pfn_estimator_correlated_2026-12-19.md).

There are 3,072 auxiliary trials, independent of both the 384 used for the starting reader and the 1,536 for the final dictionary. Each panel therefore has 1,536 trials and 3,072 working responses. Within each cohort 5% of the patients supply the original response transformation, 85% train the directions and another 10% assess agreement across panels. We reuse the exact patient partitions of the full text training run. All trials for a person stay in the same partition.

| Direction numbers | Mean train correlation | Mean correlation on 8,494 held patients |
|---|---:|---:|
| 1–16 | .934 | .925 |
| 17–32 | .883 | .866 |
| 33–48 | .821 | .792 |
| 49–64 | .719 | .665 |
| 65–80 | .600 | .510 |
| 81–96 | .521 | .381 |
| 97–112 | .471 | .292 |
| 113–128 | .440 | .223 |
| 129–144 | .415 | .164 |
| 145–160 | .400 | .106 |
| 161–176 | .389 | .069 |
| 177–192 | .382 | .048 |

Each correlation compares $Xa$ with $Yb$ for the corresponding direction on the specified patients. At this step no text model is involved. There is repeatable variation in dozens of directions. The last directions look considerably more useful in the training patients than they do in new patients. After inspecting this development diagnostic I chose the first 96 for a pilot. The 8,494 patients therefore serve as validation. A separate test is needed for that choice.

### Learning from text

Initialize the reader with the full [within-cohort training](pfn_estimator_within_study_2026-12-19.md) on 72,203 people. Fine-tune it to predict the 96 directions using the notes and dates alone. For each population use the sample variance of the error minus the sample variance of the target, averaged over directions. This equals half the average pairwise squared-error improvement with reversed sign. The [implementation](../oci/learned_axes/reader.py) computes this using centered sums. The loss gives zero credit to predicting a cohort-specific constant. Choose the epoch on the same validation patients. The canonical scores, their trial observations and the projection directions in outcome space are discarded for deployment. A new patient supplies pretreatment text only.

## Reproduction

With the [tokenized auxiliary histories](pfn_estimator_sequence_2026-12-19.md), independent panels and full starting reader prepared, use the following commands in the research artifact directory.

~~~bash
python -m scripts.estimator_lab.chart_trials lab/chart_tasks/parallel.npz --tasks 3072 --seed 8440198
python -m scripts.estimator_lab.parallel_targets lab/chart_tasks/canonical.npz
python -m scripts.estimator_lab.parallel_fit lab/neural/parallel --initial lab/neural/entire/best.pt
python -m scripts.estimator_lab.sequence_read lab/neural/parallel/best.pt lab/neural/parallel/values \
  {0..5} --bf16 --groups develop indirect
~~~

The [tests](../tests/test_estimator_parallel.py) check the canonical metric identities, recovery of a known shared direction, absence of validation influence on the fitted directions and separation of both channels of each trial. The [readout tests](../tests/test_estimator_trial_readout.py) check the gradients against explicit pairs and verify that population means alone earn no credit.
