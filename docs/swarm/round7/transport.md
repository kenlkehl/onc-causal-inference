# Projecting recurring phrase factors to unseen wording

24 December 2026 · Exposed development probes · Starting export `ab45964c` plus the supplied sentence factors

**Recommendation.** Test the projection as an optional continuous feature when a patient has no exact evidence for any retained axis. Keep exact-match masks for support decisions. The projection improved treatment prediction on these synthetic examples. It also shrank the spread of relevant factors, transferred some unrelated text and sometimes got the direction wrong. There is no evidence here for withholding an estimate or identifying an unsupported patient from a projected score.

## What is fitted

[phrase_transport.py](../../../oci/swarm_pipeline/phrase_transport.py) consumes the training and evaluation sentence sets and the four outputs of `fit_sentence_factors(..., return_known=True)`. Use the same split for both functions, including inside each nested fit. Reuse a `SentenceEncoder()` across splits within a study. It memoizes the frozen CPU fp32 TinyOncBERT mapping for a single canonical statement at a time. It does not estimate a dictionary, mean, temperature or projection across splits.

1. Filter and cap recurring training statements using the same frequency rules as the factor fit. Use at most 512. Regress their binary incidence jointly on the available standardized training factor scores, with a unit ridge on the normal matrix. Dividing the slope by statement prevalence approximates a conditional score for weakly correlated axes. Joint regression reduces associations borrowed from other axes.
2. Keep a statement for a given factor if its absolute slope times the square root of the training count, divided by the residual RMS, exceeds `sqrt(2 log(2 × statements × axes))`. This screens weak associations after adaptive factor fitting. It has no calibrated test level. Require at least two statements for each sign. Clip signed targets at ±2 to limit rare-phrase leverage.
3. Center unit sentence embeddings on the training vocabulary mean, then normalize again. For each axis, fit a ridge regression on the linked phrases. Put the origin halfway between the two sign centroids in both embedding and target space. This reduces offsets from unequal numbers of alternative wordings. The ridge penalty of 0.25 damps weak directions on the unit vector scale.
4. For each new statement compute softmax affinities to training phrases by centered cosine similarity. Temperature is half the SD of the training similarity matrix with its diagonal removed by subtracting the identity. For each axis, take the positive excess of its affinity mass over its training vocabulary fraction, divided by the remaining fraction. Uniform affinity supplies zero evidence. When every training phrase loads on one axis, use its maximum positive similarity instead.
5. Weight the bounded signed projections by these affinities. Divide each sum by the larger of one and the total weight, so weak evidence stays small. Return a new evaluation matrix. Keep exact rows unchanged, leave missing text at zero and ignore already-seen words or phrases with no retained loading. Known masks do not change.

The function uses no treatment, outcome, study identifier, manual feature, site label or ordering convention to infer semantics. It has no mapping from named phrases to states. Only frozen encoding and exact content memoization can be shared. A new query cannot affect any fitted quantity. A row containing even one exact loaded statement still uses the original full vector. This deliberately leaves partial changes in wording unresolved.

## Treatment prediction probe

Only R4 01 and R5 01–08 development draws 0 and 1 were used, via `scripts.swarm.round7_development.get_draw`. No earlier sealed suite was instantiated. The diagnostic is full-context treatment prediction with a fixed L2 logistic regression, C = 0.1, on standardized manual features and context phrase scores. It is separate from the causal pipeline. Query propensities enter only at scoring. Outcomes, treatment effects and support truth play no role. No raw public phrases were inspected to construct a lexicon.

The table shows query propensity RMSE, including patients without notes. **Exact** uses the original phrase features. **Soft** applies the projection at prediction time with the same fitted treatment model. **Manual** is a separate model without phrase features, added as a secondary check. Draw 0 informed method development. The rule was fixed before opening draw 1 in this probe.

| Development law | Manual 0 | Exact 0 | Soft 0 | Manual 1 | Exact 1 | Soft 1 |
|---|---:|---:|---:|---:|---:|---:|
| R4 01 | .25750 | .27011 | .25335 | .24799 | .25641 | .24471 |
| R5 01 | .22064 | .22892 | .16370 | .21597 | .21592 | .17288 |
| R5 02 | .26597 | .26723 | .25335 | .25450 | .25542 | .24126 |
| R5 03 | .18090 | .18505 | .16370 | .15995 | .15825 | .13903 |
| R5 04 | .07302 | .07599 | .06978 | .08708 | .09030 | .08241 |
| R5 05 | .07810 | .07893 | .07580 | .07440 | .07415 | .07433 |
| R5 06 | .08497 | .08497 | .08376 | .06816 | .06915 | .06603 |
| R5 07 | .12446 | .12746 | .12257 | .12642 | .12472 | .11617 |
| R5 08 | .11945 | .11863 | .10371 | .11869 | .11821 | .10303 |
| **Equal-law mean** | **.15611** | **.15970** | **.14330** | **.15035** | **.15139** | **.13776** |

Soft improved over exact in 9/9 and 8/9 cases. R5 05 draw 1 worsened by .00018. The same frozen sentence memoization cache populated on R5 01 had no further new entries across the remaining R5 cases on either draw. Thus these laws provide highly dependent evidence about wording. Replicating on another draw checks sampling variation within the exposed templates. It cannot certify transport to an independent vocabulary.

## Alternatives and failures

Every comparison below used the same context treatment model on draw 0. Shift is the equal-law mean of the RMS across axes of each projected query mean. It was monitored as a warning about offsets. No query mean was subtracted.

| Variant | Mean RMSE | Better than exact | Shift |
|---|---:|---:|---:|
| Exact scores only | .15970 | — | .000 |
| Ridge from the patient mean embedding | .15967 | 5/9 | .191 |
| Affinity average of signed training targets | .15678 | 7/9 | .323 |
| Axis sign centroid difference | .15419 | 6/9 | .526 |
| Axis ridge | .14715 | 9/9 | .113 |
| Ridge on nearest opposite-sign differences | .14630 | 8/9 | .238 |
| Equal average of the two ridges | .14569 | 9/9 | .167 |
| **Axis ridge with excess affinity** | **.14330** | **9/9** | **.103** |
| Opposite-sign ridge with excess affinity | .14481 | 8/9 | .264 |
| Equal average with excess affinity | .14257 | 9/9 | .181 |
| Average with excess affinity, zero on disagreement | .14242 | 9/9 | .179 |

The mean-embedding ridge used 1% of the training cross-product trace. The phrase variants used the same training target screen and centered embeddings. The paired variant subtracted the nearest opposing training phrase from each phrase before ridge fitting. In exploratory training-only polarity checks, nearby phrases often had opposite signs. Ordering held-out nearest opposing pairs was often easier than ordering arbitrary opposing pairs. This limits the interpretation of these checks. The single unpaired ridge was selected for smaller shifts and better behavior with unrelated statements. It gave up .00088 mean RMSE relative to the best mixture on draw 0.

An independent hand-written fixture mixed rehabilitation attendance, language ability and unrelated statements. A diagnostic linear readout aligning training axes with the two synthetic signs was used only for scoring. With 1,200 synthetic training and 1,200 evaluation rows, the excess-affinity method recovered the signs on 95.8% and 87.2% of cases, versus 94.3% and 62.8% without excess affinity. On rows containing only new unrelated statements the two readout RMS values fell from .167 and .545 to below .001 and .186. A remaining false signal of .186 argues against treating a transported sign as verified.

A second check generated 1,200 training records and 600 paired records with equivalent meanings in two wordings, using NumPy generator seed 853 separately per task. The comparison target was the exact factor score for the original wording of the same patient. The learner saw no pairing. A graded sleep-disruption fixture yielded an axis with correlation .727 to its exact counterpart, projected SD .186 and RMSE .894 versus 1.000 for zero. Two axes related to the binary traits above gave correlations .895 and .894, SDs .392 and .579, and RMSEs .684 and .548 versus .999 and .999. Across all five factors of the binary fixture the RMSE was .870 versus .995. Two distractor axes worsened and had negative correlations. Randomly mismatching the projected records to patients with seed 849 raised the RMSEs for the graded and two binary axes to 1.040, 1.091 and 1.138.

These synthetic tests illustrate attenuation and dependence on semantics. They establish neither causal identification nor improved ATE, conditional effects, interval coverage or support classification. If two sites independently permute the meanings of otherwise unrelated expressions, the training rows and a frozen encoder alone need not identify that permutation.

## Cost and checks

On one CPU on the shared host, cold elapsed times for 200, 500, 1,000 and 2,000 distinct short artificial statements were 26.5, 35.9, 57.7 and 92.4 seconds, including a 19.8-second first call. A reverse-order warm replay of 2,000 statements took .134 seconds. Outputs matched bitwise, including the first 64 in reverse with a fresh local cache. Long statements can cost more. From cached vectors, one fit and projection took .04–.19 seconds on these development studies.

All 18 studies matched bitwise on a singleton and a six-row reordered subset with duplicates, including a permutation of fixed training row and score pairs. This tests the added projection. It does not claim that upstream score estimation is always bitwise invariant under re-fitting. [Six portable tests](../../../tests/test_phrase_transport.py) cover exact and unknown rows, missing and contradictory evidence, replication, independent topics, malformed inputs, cache isolation, sign reversal, order and duplication.

## Reproduce the selected treatment probe

Run from the export root with the frozen default weights available. The single shared content cache in this diagnostic avoids repeated encoding of identical strings. Every projection and treatment model is refit for each study.

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/thisenv/bin/python - <<'PY'
import numpy as np
from sklearn.linear_model import LogisticRegression
from oci.swarm_pipeline.phrase_factors import sentence_set, fit_sentence_factors
from oci.swarm_pipeline.phrase_transport import SentenceEncoder, project_unseen_factors
from scripts.swarm.round7_development import get_draw

encode = SentenceEncoder()
for d in (0, 1):
    errors = []
    for key in ("r4_01", *(f"r5_{i:02}" for i in range(1, 9))):
        s, _, _, truth, _, _ = get_draw(key, d)
        tr, ev = [tuple(map(sentence_set, rows)) for rows in (s.histories_ctx, s.histories_q)]
        args = fit_sentence_factors(tr, ev, return_known=True)
        z, exact, _, _ = args
        soft = project_unseen_factors(tr, ev, *args, encode=encode)
        mu = np.nanmean(s.X_manual_ctx, axis=0)
        sd = np.maximum(np.nanstd(s.X_manual_ctx, axis=0), 1e-10)
        x, q = [
            np.clip(np.nan_to_num((a - mu) / sd), -5, 5)
            for a in (s.X_manual_ctx, s.X_manual_q)
        ]
        def fit(a):
            return LogisticRegression(C=.1, solver="lbfgs", max_iter=500, tol=1e-9).fit(a, s.A_ctx)
        manual = fit(x).predict_proba(q)[:, 1]
        model = fit(np.column_stack((x, z)))
        preds = [manual] + [
            model.predict_proba(np.column_stack((q, w)))[:, 1] for w in (exact, soft)
        ]
        errors.append([np.sqrt(np.mean((p - truth)**2)) for p in preds])
        print(d, key, np.round(errors[-1], 7))
    print("Mean", d, np.round(np.mean(errors, axis=0), 7))
PY
```
