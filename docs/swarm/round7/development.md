# Recheck on exposed development studies

24 December 2026 · After [selection](selection.md) and before independent disclosure

The selected candidate reduced mean absolute population ATE error from .0969 to .0433 on the 14 identifiable studies, each divided by the scenario outcome scale. **Most of the gain came from the six null studies.** Their mean error fell from .1638 to .0450. The eight remaining studies went from .0468 to .0421. These patients and mechanisms were available during development. There is no independent confirmation in this table.

## Released estimates

Both methods released on all 14 identifiable studies. Each row averages two draws. PEHE measures root mean squared error on the query treatment contrast. The interval hit counts use the true population effect. Error measures are scaled.

| Study | Outcome | Absolute ATE error, reference → candidate | PEHE, reference → candidate | Interval hits, reference → candidate |
|---|---|---:|---:|---:|
| R4 01 | Binary null | .1948 → .0347 | .1948 → .0347 | 0 → 2 |
| R5 01 | Continuous null | .0530 → .0387 | .0530 → .0387 | 1 → 2 |
| R5 02 | Binary null | .2435 → .0616 | .2506 → .0616 | 0 → 1 |
| R5 04 | RMST | .0186 → .0173 | .1715 → .1433 | 2 → 2 |
| R5 06 | Binary | .0298 → .0294 | .2525 → .2128 | 2 → 2 |
| R5 07 | Continuous | .1203 → .0980 | .1517 → .1346 | 1 → 2 |
| R5 08 | Continuous | .0184 → .0237 | .3104 → .2571 | 2 → 2 |

Absolute ATE error improved on 10 draws and worsened on four. PEHE improved on 13 and worsened on one, averaging .1978 and .1261. Mean scaled interval width fell from .1851 to .1754 and population hits rose from 8/14 to 13/14. Query propensity RMSE fell from .1539 to .1342. Out-of-fold context propensity RMSE fell from .1496 to .1131. Scaled arm RMSE fell from .2518 to .2135. Both query propensity and arm errors improved in all 14 comparisons.

Both methods beat their own constant ATE on six of the eight non-null studies. Both remained flat on R5 07. The reference opened on two nulls. The candidate opened on none, but still missed zero on R5 02 draw 0. Its estimated effect was .0725 with interval [.0191, .1259]. Suppressing variation does not correct a biased mean.

## Studies with a support gap

The reference released on all four, provided no containing range and missed all 250 unsupported queries. The candidate withheld on all four. Its empirical bounds contained each population range in these draws. No point estimate gets accuracy credit on these studies.

| Gap | Correct warnings | Missed | False warnings | Correctly clear | Ambiguous among correct warnings | Ambiguous among false warnings |
|---|---:|---:|---:|---:|---:|---:|
| Follow-up, R5 03 | 116 | 48 | 48 | 288 | 109 | 48 |
| Assignment, R5 05 | 86 | 0 | 41 | 373 | 86 | 41 |

Every correct warning used the relevant mechanism. All 89 false alarms came from ambiguous matches. Neither method warned on any of the 3,600 queries in identifiable studies. If these were the independent studies, the 89 new false warnings alone would violate the decision rule. The [support](support.md) and [follow-up](followup.md) notes describe other difficult examples.

## Execution

All 36 workers loaded frozen TinyOncBERT. All reported zero numeric mentions. This panel cannot validate that encoder path. Both follow-up suppressions occurred before outer fitting. The two assignment suppressions occurred after fitting. Each of these four records lists its support exit as one root fallback. No forest fallback occurred. In the candidate's 14 eligible studies, the average phrase assignment weight was .5601, positive in all 14. The sparse prior received positive weight above 10⁻⁸ on 13. The sparse assignment model received that much on 11. There is no component attribution from these bundled fits. Median fit times were 620 seconds for the reference and 578 seconds for the candidate with four workers on a shared host. Early exits affect those medians.


The [predictions and worker logs](public/development.tar.xz) are from the selection revision `1dca87c2`. The [roster and settings](public/development.json), [all method results](public/development.csv) and [paired comparisons](public/development_pairs.csv) were replayed from those original bytes with the later import checks and [scoring corrections](protocol.md#checks-of-the-scoring-and-isolation-code-after-candidate-selection). No model was refit for that replay. The exposed workers had the full local OCI package available. All observed local imports passed the narrower check. The independent trial will use only the restricted worker tree.

Run `~/thisenv/bin/python -I -B docs/swarm/round7/public_replay.py development` from the matching clean estimator archive with the frozen encoder assets.

The prediction digests, settings, pair assignments, release decisions and both primary loss columns matched the original collection exactly. The current tables also record the union of the two tests for variation and explicit inclusion of zero. Using a stable centering convention changed six dispersion or association fields by at most 6.67 × 10⁻¹⁶ and the corresponding centered PEHE changes by at most 1.12 × 10⁻¹⁶.

## Checks of the post-trial source

The [diagnostic](legacy.md) and [discrete support](support_order.md) changes were prepared independently of the new scenarios. After scoring, repeat the selected regression suite, both methods on the 18 public development inputs, and the public acceptance checks using those exact amendments. Compare all prediction digests, release flags and warning counts. Retain the new records separately. Recheck both precommitted source hashes before running. These are software checks on public data. They cannot revise the comparison, erase a veto or answer whether the revised screening would have changed an independent result. Do not fit again on the new scenarios.
