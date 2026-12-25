# Round 8 evidence and replay

25 December 2026 UTC · [Decision](report.md) · [Design](design.md) · [Analysis plan](protocol.md) · [Operations](operations.md)

The starting revision on `swarm/bounds-and-hillclimb` was `60fe614d`. The independent brief was committed at `cb65675e` and the paired analysis plan at `7a37657c`. The coordinator checked the seven file digests and manifest before accepting the source disclosure. The author and private reviewer were allowed to communicate with one another. Before locking the estimator, only readiness and commitments came back from that side. The [separation rules](firewall.md) operated on a shared machine and account. Hashes bind the submitted files. They cannot prove isolation from unlogged browsing or selection.

## Consecutive commits

| Commit | What it establishes |
|---|---|
| `1d5303d0` | [Estimator lock](lock.json) with public evidence already committed, including the decision to retain off. All seven generator-side files were still undisclosed to the method side. |
| `07361f5b` | Exactly seven matching files added. Verified the scoped inventory of 724 files. The 39 generator tests passed. The [independent mathematical review](honesty.md) reproduced byte for byte. The source drop retains a trailing blank line in the design note to preserve the committed bytes. |
| `77d7f486` | The [seal](evidence/seal.json) binds 96 original studies, stripped inputs, payloads, truths, code and settings. The [authorization](evidence/authorization.json) lists every scheduled comparison. |
| `4322f63a` | Frozen [inventory](evidence/frozen.json), [jobs and receipts](evidence/jobs.json), [logs](evidence/process_logs.json.xz) and [predictions](evidence/predictions). No scores in this snapshot. |
| `1ab4bd16` | [Official scores](results/summary.json) from the frozen files. The [independent recount](independent.json) ran on an export of `4322f63a` before official scoring. All 96 studies, 400 scheduled outputs and 496 paired contrasts reconciled. |

Each study has 1,024 context and 256 query patients. Each of 12 laws contributes eight draws. The 320 multimodal jobs and 80 tabular jobs used fresh CPU processes with 12 concurrent slots, five folds and one fold worker. The 374 jobs reaching the outer folds and the 26 early withdrawals are counted together in the scheduling totals. The first recorded job started at 04:31:06 UTC, the last finished at 08:36:57 UTC. Worker wall time was 4 h 5 min 51 s. Timed estimator calls summed to 172,408 seconds across workers. The median was 448 seconds, including early withdrawals in the distribution. The machine also hosted some public tests. These times are descriptive.

All first attempts succeeded, with no retries and no forbidden events recorded by the worker checks. The controls on worker imports, file access, derived inputs and prediction receipts are described in [operations](operations.md). They do not provide operating-system isolation. No earlier sealed estimator run was repeated.

## Activation and denominators

- Each multimodal mode received the same factual bytes. Frozen TinyOncBERT was active on all 320 multimodal inputs. All 320 numeric preparation records reported no numeric mentions. This concerns the numerical text extractor. Typed lab, vital and patient-reported series remain separate inputs. MIL, unfrozen fine-tuning, the optional joint and follow-up enhancements and the earlier six-option intervention were outside this comparison.
- Among 80 multimodal studies, off and presence each reached the outer fits in 79, and bag and sequence in 68. The other jobs withheld before estimation. Presence columns were attached in all 395 applicable presence folds. Both tiers were attached in all 340 applicable bag folds and all three in all 340 applicable sequence folds. A nonzero width alone says little about whether a learner used it. Comparing sequence with bag changed the ATE or conditional predictions in all 60 comparable multimodal studies. The 16 tabular controls had identical estimates and dispositions across the four encounter modes. The optional manual screen ran only in its own 16 control jobs.
- The 496 rows in [paired.csv](results/paired.csv) are five comparisons on all 96 studies and one on 16 controls. A paired row can represent a withdrawal. The [400 individual rows](results/cells.csv), [law summaries](results/laws.csv) and [query observation states](results/query_feed.csv) preserve additional denominators. No study returned a point with an abstention advisory. A separate results reviewer checked all 50 law rows, the 936 feed rows pooled back to cell counts, paired losses, changes in support, Monte Carlo SEs and leave-one-law-out means against the exported tables. That review did not have the raw arrays.
- The [support inspection](support.md), [additional identification check](review_identification.md), [population reductions](information.md) and [diagnostic tables](diagnostics.md) provide context. The population reductions used disclosed source before scores. Support examples, regroupings and descriptive error decompositions followed disclosure. The [weight calculation](weight_diagnostics.py) and [comparison renderer](contrast_view.py) were already in the lock. No supplemental result changes a score, denominator, veto or model.

## Source drift and public testing

The [first public run](public/probes.json) and [safeguards](public/safeguards.json) bind the original sources. Disabling the trial worker and launcher changes those fingerprints, even with the predictor unchanged. To check the effect of retirement, I independently executed all 65 probes and 242 safeguards in a clean public copy containing the two retired entry points. It excluded the private generator. After removing a blank line between imports in the retired launcher, I reran all 242 safeguards and verified that the 65-probe source fingerprint was unchanged. The verification command’s commit constants were placeholders at that time. They participate in neither source fingerprint nor estimator execution.

All [closing probe measurements](public/closing/probes.json), settings and outcomes matched the originals exactly after excluding the source identifiers. This includes the added-noise failures. The 242 [closing safeguards](public/closing/safeguards.json) all passed and matched their original test roster and outcomes. The bindings cover the source sets specified in `round8_probes.source_id` and `round8_safeguards.binding`. The current-source check below verifies the closing bindings against the actual checkout.

The [59-file regression selection](public/regression.csv) ran on the earlier public copy `reg` in the [pilot overlays](public/pilot_sources.json.xz) before the attached-tier check. It returned 760 passes, one GPU skip and nine inherited failures. Counts were byte-identical to the [previous selection](../round7_response/tests.csv). Test names and assertion messages matched all nine older failures, two in V3.1, three in V3.2 and four in V3.3. The direct V3.5 tests passed. This is a selected regression check. The whole repository has not been certified green.

## Verify without refitting

From the closing checkout in the project environment, use the following commands. Keep the Git objects for the revisions above and the publication commit locally available. The first command can take several minutes because it regenerates synthetic inputs and checks the stored arrays. The second additionally checks the closing source files, so later estimator edits can make that command fail.

~~~sh
python -I -B scripts/swarm/verify_round8.py --full
python -I -B docs/swarm/round8/check_closure.py --current
~~~

The reader checks the publication against Git, reruns scoring in the historical export and compares generated outputs with the stored files. Full mode also replays the independent recount, public summaries, calibration, support examples, population reductions, later identification checks and offline HTML. It does not retrain a model. The separate [truth review](honesty.md) gives the command for its full innovation and draw checks. Only read-only replay is supported by the retired trial entry points. For a new research study see [using encounters](use.md).
