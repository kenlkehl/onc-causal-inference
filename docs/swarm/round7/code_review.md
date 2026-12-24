# Independent pre-lock code review

24 December 2026 · [Original public integration `686a266d`](review_before.sha256) · [Estimator repair overlay](review_replay.sha256) · [Scoring replay `ae8fd259`](review_scoring.sha256)

I reviewed V3.5 and its optional sparse, phrase, assignment and follow-up paths, plus the public worker, lock, trial and scoring code. I used isolated exports and synthetic unit fixtures. Revision names came from the coordinator. Line numbers below refer to the original export unless stated otherwise. Findings were sent before the estimator lock.

## Estimator findings and replay

**Training residuals.** At `unified_v3.py` lines 10231–45 and 10793–10801, predictions for half A used simplex weights learned on half B. The predictions used to learn those weights on B had themselves been fitted on A. Labels in A could therefore affect A's own nuisance residuals. Related paths at 10288–92, 10839–44 and 11214–11329 include further training splits, scaling and clipping.

**Calibration.** The Platt training vector at `unified_v3.py` lines 10300–07, the nested Tan anchor at `round3_components.py` lines 1329–34 and 1423–26, and continuous midpoint calibration at `unified_v3.py` lines 9538–44, 9600 and 9793 reused inputs influenced by the rows held out for the internal comparison. Each comparison needs predictions, targets and scales built from its own training rows. Final refits can use the complete outer training set.

Run the [standalone probe](auxiliary_probe.py) from either reviewed estimator root.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B docs/swarm/round7/auxiliary_probe.py
```

The 180-patient continuous fixture has eight queries and two recurring statements. The probe fixes the first outer training complement and three inner folds. It changes only fold 1, then compares predictions on those same patients as designated held-out rows and as auxiliary training rows when fold 0 is held out. Maximum absolute changes below use original outcome units after reversing local scaling.

| Original source, fold 1 edit | Auxiliary μ₀ | Auxiliary μ₁ | Auxiliary propensity | Platt input | Held μ₀, μ₁, propensity and both Riesz weights |
|---|---:|---:|---:|---:|---:|
| Add 12 to outcome | 0.483939 | 0.122854 | 0 | 0 | 0 |
| Reverse assignment | 0.039992 | 0.082071 | 0.061470 | 0.030100 | 0 |

On the repair overlay, reversing assignment produced zero changes. Shifting outcomes changed auxiliary means by at most 1.28 × 10⁻¹⁵. All other columns stayed unchanged. An extended interaction fixture previously moved an internal Tan temperature prediction by 0.05982 after assignment reversal and midpoint calibration training inputs and targets by 8.566 and 0.088 after an outcome shift. The repaired comparisons were unchanged. The designated nested effect direction with sparse prior enabled stayed within 9 × 10⁻¹⁶. These findings concern internal training. They do not quantify bias on independent studies.

**Incomplete follow-up evidence.** An unrelated familiar topic could suppress a warning about an unobserved topic. The [query patch and reproduction](followup.md#missing-topics-in-follow-up-queries) corrected two such queries in both treatment orientations. Training and validation features, context groups and withholding decisions matched across 18 paired synthetic checks. All 25 follow-up and joint support tests passed.

## Scoring and evidence

The original `round7_score.py` lines 275–295 and 491–501 credited either warning mechanism and did not veto new false warnings. A synthetic 50-cell table improved both primary losses, released all identifiable cases and correctly suppressed and bounded structural cases. The candidate warned every patient, always using the wrong mechanism on unsupported patients. Correct warnings fell from 200 to zero and false warnings rose by 9,800. The original switch passed. In the scoring replay the correct-mechanism and new-false-warning vetoes both blocked the switch. The sensitivity decision still passed.

The revised checks rejected an exact-zero powered target, missing multimodal histories and column-shaped context truth that could silently broadcast. They also check consistency across draws, record effective note pooling and audit per-fold activity. The secondary error decomposition is algebraically consistent and separate from the decision. I traced the staged source checks, generator exclusions, anonymous factual payload, worker imports, saved predictions, receipts and pre-scoring regeneration. Recovery refuses a retry once a prediction or receipt exists.

Residual validation gaps in `ae8fd259` were reported to the coordinator. Synthetic records passed `round7_trial.py` lines 105–166 with binary query means shifted above one, context propensities of two or an exact-zero control labeled non-null. At lines 417–422, an unknown receipt import with a null digest passed the lookup. Removing `effect_attenuation` passed `round7_evidence.py` lines 375–397 and then failed in `round7_score.py` at the activity summary. These are input-validation counterexamples. I have no evidence that such records occurred in a study.

## Other checks and limits

On the CPU path without neural encoding before the cross-fit repair, treatment reversal in continuous, binary and RMST fixtures negated the ATE and exchanged query arm predictions within 7 × 10⁻¹⁰. Changing only the first outer validation fold's outcomes in the binary and RMST fixtures left its five exported nuisance arrays unchanged. A continuous singleton query changed its effect by 5.8 × 10⁻⁹ with unchanged ATE, selection and weights. On the repair overlay, 12 small-sample reversal pairs across the three endpoints agreed within 6 × 10⁻¹⁶ on the ATE and the original control versus relabeled treated means. These are fixture checks. Some outcome-free transformations are fit once per outer complement and sliced at deeper levels.

I observed 117 distinct original public test passes and 46 revised trial and evidence passes. A foreign-import test required its temporary directory outside the copied source root. I skipped the Git-dependent test and inspected width code statically. I found no routing on law identity, known effects, benchmark seeds or generator-specific wording in the reviewed candidate paths. Public development results informed the methods and thresholds.

I did not access private generators or study data, instantiate laws, fit a benchmark, load model files or inspect live Git history. These replays precede final integration. They cannot establish account-level isolation, final component activation, executed lock integrity or generalization.

## Coordinator follow-through

The [auxiliary repairs](auxiliary.md) and four estimator hashes in the reviewer's replay are present together at `91291a49`. Copy this probe into an export of each historical revision before running it. The older `686a266d` label refers to the estimator, not to the uncommitted trial scripts in the original review snapshot. The original guard gaps were reported before publication. Check the recorded file hashes when comparing snapshots.

The additional validation gaps in the scoring replay were fixed at `d3da0f70` with new tests of invalid arm means and propensities, inconsistent tabular controls, null file digests and missing or infeasible effect shrinkage. The combined trial, evidence and paired-width tests passed all 55 cases, including the local Git test. The separate integration check of the auxiliary fixes included 45 passing tests.
