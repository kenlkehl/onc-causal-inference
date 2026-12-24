# How the Round 7 comparison was isolated

24 December 2026 · Synthetic studies · All times are UTC

The project used a new set of laws after Round 4 had consumed R6. The [starting response](../round4_response/report.md) identified specific weaknesses worth testing. The [protocol](protocol.md) specifies the study groups, targets, five draws per law, two primary measures, failure handling and promotion criteria. The scoring and release clarifications were appended before disclosure. The independent generator reviewer saw the original protocol, which matches exactly the first 42 lines of the final version. The [method choice](selection.md) was fixed before the public acceptance and post-selection runs. No private case was used to choose options.

## Who saw what

The author built a new synthetic generator. An independent honesty reviewer read its private design and tests and performed [a separate check](honesty.md). Through the estimator lock, the coordinator received administrative status, names, digests and general methodology, without the new design or results. Independent method developers, a mathematical reviewer and software reviewers worked with the [public brief](firewall.md), synthetic controls and the permitted development data. Method findings were shared with the coordinator. The public reports include unsuccessful options and the limits of the recoverable [pilot records](public/pilots.csv).

The [reviewer of the inference code](code_review.md) traced internal feedback in nuisance fits. Other reviewers checked legacy behavior, survival estimands, support, isolation and the switch logic. An independent implementation of the [numerical recount](recount/README.md) was completed before disclosure, using only formats and requirements. The candidate choice stood after five public noise failures. Two further reviews identified [sensitivity to column order](support_order.md) and a [change in legacy reporting](legacy.md). Both corrections were prepared outside the estimator source and committed as non-executable diffs before disclosure.

The authors worked in separate directories under a common Unix account. These are procedural controls. A digest identifies bytes. It cannot prove exclusive access, complete disclosure of earlier work, or the absence of undocumented runs. No previous sealed suite was used for estimator fitting in this round.

## Pre-launch checks

| Time | Commit | Event |
|---|---|---|
| Before the lock | `1dca87c2` | Select one reference and one research candidate |
| Before the lock | `2f7909b6`, `7940dc96` | Correct exact tie and null scoring, narrow worker files and validate public evidence |
| Before the lock | `10b10cc6`, `e4d62ebf` | Specify two post-score corrections |
| Before the lock | `dde62615` | Publish the final development checks and post-score verification plan |
| 21:47:05 | `70d2350a` | Lock method settings, encoder files, installed software and the seven generator and review digests |
| 21:47:11 | `0872ac6f` | Add just the seven matching files |
| 21:49:39 | `96b850d2` | Commit the ordered 50-study roster and authorize 100 fits |

The [lock](lock.json) followed comparison of all 757 tracked files in scope with the working source. The combined generator revision contained 765 files in scope. Only 26 were allowed in the isolated worker source tree, including the factual runner. Each worker receives its method name and one file with the same generic filename, from a fresh working directory. Before fitting it checks the schema and survival aliases. Both methods receive identical bytes. The trial validates the payload and input digest before and after fitting, local imports against the recorded digests, CPU encoder configuration, numeric preparation, fold activity and the prediction round trip.

All 59 generator tests passed, including 16 surface diagnostics using the frozen tokenizer. The [independent script](check_truth.py) reproduced [its previously committed output](truth_checks.txt) byte for byte. The script covers 50 new studies, the 18 public development studies and 450 reserved random stream states. We separately loaded every actual serialized input. All had 1,200 training patients and 300 queries. The 120,000 notes had dates from day −60 through day −1. The manual column labels and study IDs were anonymous. We found no generator IDs or reference labels in their headers. Six symptom series names survived. They identify families and remain constant within a study. A source review found no learner routing by those names, specific text slots, seed bank or assay lists.

Two fingerprint conventions need care in a reproduction.

1. The [generator](design.md) reports the hash of concatenated input digest bytes in generator order. The launch uses alphabetic order by law, then draw. My first direct comparison used the latter ordering for the former digest. Reordering by the documented generator list reproduced `54116b6aff8d76e804175083f1b81a7e87f69e472641ebf3c2066943727ab7b5`. In launch order the same inputs give `980db7934646d89b0a44e18563ace9ec26edb8d2026568be6e4c7c8b8ff5c299`. The sorted original and anonymous list digests agree with the independent reviewer.
2. Structural cases carry undefined or infinite efficiency references. The independent script uses Python JSON nonfinite values in its diagnostic hash. The trial tags them explicitly for strict JSON. We checked both encodings against the same freshly regenerated targets. Every individual trial fingerprint and the independent list digest matched. Only the ten structural encodings differed.

## Scope of the scientific checks

The [design](design.md) and [honesty review](honesty.md) distinguish the distribution of observed clinical states from surface wording. Two additional reviewers examined the disclosed generator without fitting either estimator. The missing-history outcome law averages over the unrecorded quantity. In that law assignment does not depend on the unrecorded value after conditioning on observed fields. The restricted survival targets include the mass reaching day 270. A support gap allows observationally equivalent effects on opposite sides of zero. The reference signal describes a known effect direction, and a fitted pipeline must first learn it.

The two support pairs share population structure across independent samples. Their affected subgroups can be specified by one observed category. All three powered laws include a recent finding interacting with a low-cardinality manual field. All patients in a multimodal study have two notes. The missing history concerns a symptom measurement. The clinical quantity is always smaller than the pulse. The generator varies wording but its short repeated statements, fixed fields and cues favor some feature maps. The text comparison assumes clinical equivalence across phrasings that may never occur at the training site. Successful decoding of the underlying state does not imply a learner can recover it.

The survival policies use fixed withdrawal dates drawn from days 28, 84, 140 and 210. The [additional timing screen](followup.md) has a continuous-time reference, so its p-values have no calibration guarantee here. Both the support decisions and individual warning counts are observable. Similarly, empirical completion bounds describe the context cohort. Comparing them with a compatible population range is a performance check without a population coverage guarantee.

## Execution record added after scoring

The [launch receipt](evidence/started.json) records 12 CPU workers at 21:50:30. The [prediction inventory](evidence/frozen.json) was frozen at 23:20:46 after all 100 jobs succeeded on the first attempt. Each pair used identical factual bytes. The order of methods alternated between successive studies. No scores or predictions were inspected during fitting. Revision `af2cefd2` committed the full predictions and receipts at 23:20:58. The first comparison at `03a665c1` followed at 23:21:48. Read-only verification regenerated all four original result files byte for byte. The [independent calculation](independent.json) agreed on cell metrics, both primary endpoints, paired Monte Carlo SEs and the two decisions.

The additional follow-up screen recorded 560 arm and landmark fits, zero solver failures, and **zero** groups reaching the timing test. The issue with ties therefore limits interpretation of this study as a test of that procedure. No p-value from that screen determined the results. The [post-score manual inventory](manual_columns.csv) found no missing manual values or changed level counts. All ten tabular controls had 128 eligible columns, leaving 96 beyond the original direct treatment scan. The eight multimodal laws had only one or two such columns per study. This inventory cannot determine what any modified screening algorithm would have done.

The launch and score paths were retired at `9d81748b`. The two announced corrections are both present at `fb99b854`. No estimator was rerun on these laws. Repeating the trial now would constitute use of exposed data.
