# Astra — Round 9 Final Post-Sealed Audit #3

**Archival commit** `0e20797a5919577cf541fa7bff753a1127979a80`  
**Audit disposition** **ACCEPT ARCHIVAL RECORDS WITH QUALIFICATIONS**  
**Scientific disposition** **FAIL — 1/6 blind `d8_strict` gates passed**

I independently reproduced both archived scorecards, verified the prediction commitments, confirmed permanent retirement, and reproduced the serialization hotfix's statistical neutrality on two synthetic RMST studies.

I found **no evidence of prediction substitution, unauthorized statistical changes, threshold relaxation, or contamination in the examined evidence**. I identified several important verification and scientific discrepancies, including a previously understated Gate 4 reason-recall failure.

Two certifications require qualification. Historical blindness cannot be established conclusively from filesystem evidence alone. Full numerical reconstruction of the frozen text controls requires estimator fits prohibited by this audit's zero-fit rule.

---

## 1. Executive certifications

| Certification | Verdict | Independently established |
|---|---|---|
| Frozen Git custody | **PASS** | Exact HEAD, clean worktree, intended production-code changes only |
| Primary interrupted archive | **PASS** | 424 committed predictions, eight identical serialization exceptions, no scorecard |
| Record 1 offline reproduction | **PASS** | 424/424 predictions, 216 strict v3 digests, complete scorecard reconciliation |
| Record 2 offline reproduction | **PASS** | 432/432 predictions, 224 strict v3 digests, exact two-commit roster |
| Frozen text controls | **QUALIFIED** | 192/192 study identities and control schemas, 1,728/1,728 feature counts, summary and tokenizer provenance |
| Gate 6 | **PASS** | 9/9 archived probes authenticated, including frozen Probe 6 baseline |
| Option-B statistical neutrality | **PASS** | Two synthetic studies, exact zero ULP on all statistical outputs |
| Permanent retirement | **PASS** | 10/10 retired, zero active, 48 execution-refusal checks |
| Blinding and no contamination | **QUALIFIED PASS** | Chronology and commitments consistent with the authorized account |
| Scientific promotion | **FAIL** | Gates 1–5 failed under both records |

### Audit restrictions observed

- `git status --porcelain --ignored` was empty before and after auditing. Final output length was **0 bytes**.
- No workspace or archive files were created, modified, or deleted.
- Python checks used `PYTHONDONTWRITEBYTECODE=1`.
- **Zero estimator fits on any retired or protected suite.**
- Estimator execution was confined to independently constructed synthetic studies.
- Both locked prose suites remained untouched. No associated run artifacts were found in the examined archive inventories.

---

## 2. Custody chain and provenance

### 2.1 Commit chain

The parent relationships are exact and uninterrupted.

| Commit | Purpose | Recomputed `worktree_content_sha256` |
|---|---|---|
| `26c2d843` | Frozen launch | `73cb88c3f065bbd080093324f8c684619a222ca8e0ca724d42ff3850377671c4` |
| `a60fe84f` | Option-B serialization correction | `dc0b7e03fc65f8813323adcd7b4e0df60a17e10cb8f8b5e17714d417f4213469` |
| `b6de1036` | Permanent retirement | `99e824021460bb283c8a799b72cbe773227fcea74c3c8c7e741c693da070b635` |
| `0e20797a` | Archival HEAD | `09b13c108a3f947d390b9ef866142bff05c49024ba5b3d00e8f3d7b2d8571380` |

The hash construction matches `scripts/swarm/run_r9_sealed_eval.py:315–323`. Historical values use the archived clean-worktree provenance. The current HEAD's cleanliness was independently checked.

### 2.2 Exact production diff

| Path | Added | Deleted |
|---|---:|---:|
| `oci/swarm_pipeline/round3_components.py` | 1 | 0 |
| `scripts/swarm/run_sealed_eval.py` | 5 | 2 |
| `oci/swarm_pipeline/schema.py` | 0 | 0 |
| `oci/swarm_pipeline/unified_v3.py` | 0 | 0 |
| `oci/swarm_pipeline/arm_calibration.py` | 0 | 0 |
| `benchmarks/` | 0 | 0 |
| `scripts/swarm/run_r9_dev_sweep.py` | 0 | 0 |
| `docs/swarm/round9/protocol_r9.md` | 0 | 0 |

The estimator and benchmark trees at `26c2d843` also match the designated frozen baseline `de812e63`.

Outside the requested production-code scope, the hotfix added 153 regression-test lines, retirement changed its runner tests, and the archival commit added 21 evidence files. All **21/21** archived Git files match their corresponding external files byte for byte.

**Threshold verdict — PASS.** The entire `d8_strict` profile remains unchanged. Its numerical thresholds match the sealed protocol, subject to the adjudication issues discussed below.

One correction to the audit brief is material. The registered Gate 2 PEHE improvement requirement is **15%**, not 10%. The 10% requirement applies to Gate 5 F3 improvements.

Evidence: `scripts/swarm/run_r9_dev_sweep.py:151–210`, `docs/swarm/round9/protocol_r9.md:134–168`.

### 2.3 Independent generator and encoder authentication

| Commitment | Recomputed SHA-256 |
|---|---|
| Sealed manifest | `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6` |
| Generator source | `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783` |
| Encoder weights/configuration | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` |
| Combined tokenizer definition | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` |
| Individual tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` |
| Frozen strict schema | `c4d5d729f12daa10b5fb78cd8cd7d791b7ef06bb4e5b4ae4f88f6e331ea68b53` |
| Frozen protocol | `cc8acf77f4170fc0052cc43fa595f199d5448d27d4e2fe808b60300fa15b9021` |

I also reconciled the separate neural-text fingerprint `281feee5…` against its distinct filename-delimited hashing implementation across all 400 non-null occurrences. All 32 non-null neural-numeric weight fingerprints matched the encoder commitment.

Evidence: `oci/swarm_pipeline/unified_v3.py:208–249`, `oci/swarm_pipeline/neural_numeric.py:281–329`.

---

## 3. Primary interrupted archive and Option-B

For the citations below, the archive root is `docs/swarm/round9/sealed_eval/`.

- **A** = `adv_r9_sealed_m4/`
- **B** = `adv_r9_sealed_m4_scored_frozen_424/`
- **C** = `adv_r9_sealed_m4_hotfix_addendum/`
- **H** = `C/hotfix_8draws_only/`

### 3.1 Independently recomputed archival commitments

All supplied expected hash prefixes matched. Every file commitment in both verification reports reconciled.

| Artifact | SHA-256 |
|---|---|
| A emission commitments | `2e38303c3840f8b3f148280fc897a1e9072ec5e5f52130034785961fa11d4983` |
| A internal and external claim | `2e00f4343b0b58e85953689ad38c2919738455d14468dd85872da8b17284c258` |
| A external completion ledger | `6719016a38117a1698795d2096f550efbb02bcda68d1fdac3f7e302d2d26cf84` |
| A run metadata | `b99f88b34f654efb5d1000398a1ab68049f258cc192bc357509485c3de7bf113` |
| A/C frozen text controls | `51ce6d3b88e6ea509bdde0f770bc2d3e58261370d460adef656033de32e0daa6` |
| A/C Gate 6 | `4d9e56deef08d4672ae96c15ebe3fbad748ae2b52691ffc55cc9896e035ac143` |
| B scorecard JSON | `d46843b62da25ce6b90dc8a00deecb585d37c19bbd71e94ce5fa26d7f2529ce4` |
| B scorecard Markdown | `e8a9b090a69828c72c4cfba795bf741c2e00e634ea2a142c5285c71e5e0c7c4a` |
| B per-law CSV | `9c96b4f7c26dea36d99115587420eba6e9c6124590aef02c69da392a40952053` |
| B verification report | `41b78513691fe2b25cc49a6271c90aa76d8ee8a04d39215edcf2c3b7cfccb958` |
| H eight-job commitments | `d93bb8a96a4c2cf7e8a80d78aabd437518fe85dac75764f2b3434b6b92951a38` |
| H run metadata | `ef5605f29a19786d4b8e51eecc8834815aaca9831a00c4940559f05c3ad596e5` |
| C combined commitments | `27c72c7981a0f8da54f829c064098bbc7d57fb9f1c5bc3a144e2e107e9dd0a88` |
| C scorecard JSON | `b3b82aa92b746ff9e301259069aa70823b4aa56b903b84b1d10a4754fee9d8f2` |
| C scorecard Markdown | `5f4d0417af345228b770129391296cd678a3218c0d378a3be701d394312ed6d2` |
| C per-law CSV | `1a20176e85635fa5dc0fe78e5360ed4fea24e739ca5fc69372efaa2ed2f2b41f` |
| C verification report | `6182b5e956d299e96bbed30c4cd562f434f012694273e7954f5d6c40bd2ef9e8` |

The external claim and ledger are physically located beneath `A/external_claim_archive/.r9_sealed_one_shot_claims/`, an additional hidden directory omitted from the abbreviated audit paths.

### 3.2 Interrupted execution

I verified:

- Exactly 424 unique commitments and 424 unique external ledger entries.
- Every ledger-bound job JSON, commitment JSON, prediction filename, prediction SHA-256, bundle digest, runtime, claim identity, and nonce.
- Zero ledger entries predating their emission commitments.
- Zero reversals in ledger recording chronology.
- Eight failed jobs, all candidate draws `d0–d7` of `f5_negctrl_small_n_valid`.
- Identical exception messages and tracebacks across all eight failures.
- No scorecard anywhere underneath A.

The recorded interruption state is intact.

| Field | Verified value |
|---|---|
| `status` | `interrupted` |
| `recovery_count` | `0` |
| `scoring_locked_utc` | `null` |
| `scorecard_sha256` | `null` |
| `completed_utc` | `null` |
| `n_resumed` | `0` |
| `n_errors` | `8` |

Evidence: `A/one_shot_execution_claim.json:5–33`, `A/run_meta.json:24–38`, `A/external_claim_archive/r9_sealed_m4_run.log:45–77,815–818`.

### 3.3 Serialization failure — P1, corrected

The exact failure was:

```text
ValueError: Missing required r9_pred_digest_v2 key: 'streams'
```

The execution path establishes that the estimator returned before the failure occurred.

1. `run_r9_sealed_eval.py:1372–1376` completes `fit_predict` and enters serialization.
2. `run_r9_sealed_eval.py:811` requests strict v3.
3. `schema.py:2156,2072` constructs the v3 payload through the inherited v2 payload.
4. `schema.py:1870,1695` requires the missing field and raises.
5. `round3_components.py:4643–4663` contained the incomplete inactive diagnostic.

The hotfix supplies the four stream names already used by the active path. It changes no numerical branch, screening statistic, weight, threshold, or outcome calculation.

**Strict schema validation was not weakened.**

### 3.4 Independent synthetic neutrality experiment

I extracted the actual historical and corrected proposal functions from their respective Git objects and substituted them in memory into the otherwise unchanged unified pipeline.

| Synthetic RMST study | Historical result | Hotfix result | Maximum statistical ULP difference |
|---|---|---|---:|
| 44 context rows, low censoring | Missing `streams` | Strict v3 succeeds | **0** |
| 64 context rows, low censoring | Missing `streams` | Strict v3 succeeds | **0** |

Both experiments compared `mu0`, `mu1`, `cate`, `propensity_q`, `ate`, `ate_se`, and both CI endpoints byte for byte.

The second study also passed full-argument validation under both versions before digest construction.

The read-only environment prevented an optional residual-MLP training dependency from using temporary storage. Consequently, the synthetic runs used its existing fallback path. The recorded fallback exception text differed between runs. All statistical outputs remained identical. This qualification limits the experiment's coverage of optional learners.

The source-level dataflow independently supports statistical neutrality. `unified_v3.py:6583–6603,6687,16527–16533,18600` propagates the diagnostic as metadata.

**I certify zero-ULP neutrality for the tested synthetic studies.** The eight original failed draws have no persisted pre-hotfix predictions, so their individual counterfactual equality cannot be measured directly.

---

## 4. Independent offline verification

### 4.1 Prediction-level results

| Verification | Record 1 | Record 2 |
|---|---:|---:|
| Expected canonical jobs | 432 | 432 |
| Committed predictions | 424 | 432 |
| Prediction byte hashes matched | 424/424 | 432/432 |
| Full-argument validation | 424/424 | 432/432 |
| Candidate strict v3 digests | 216/216 | 224/224 |
| Baseline v1 digests | 208/208 | 208/208 |
| Regenerated input digests matched | 424/424 | 432/432 |
| Oracle metric reconciliation | 424/424 | 432/432 |
| Deterministic job discrepancies | 0 | 0 |
| Scorecard JSON equality | Exact | Exact |
| Rendered Markdown reconciliation | Exact | Exact, including separate provenance notice |
| Per-law CSV byte equality | Exact | Exact |
| Authoritative single-commit verification | **False** | **False** |

The canonical roster was independently regenerated from the frozen law registry.

- 26 laws × 8 draws × 2 factual variants = 416.
- Eight digit-blind and eight value-randomized candidate controls = 16.
- Total = **432**.

All 424 original prediction files in C were byte-identical to A. All eight additional files matched H. The combined JSONL was exactly the union of those two commitment sets. I also compared copied job and individual commitment JSON files.

I regenerated ground truth without executing estimators, checked study input digests, reconstructed predictions from `.npz`, validated the complete context arguments, recomputed statistical and metadata digests, and independently rescored the oracle metrics.

The complete scorecard comparison included all **59 Gates 1–5 checks**, Gate 6, per-law results, and per-family results. I separately reaggregated the principal statistics without calling the registered aggregate scorer.

### 4.2 Record 1 reporting discrepancy — P2

The frozen verification report transparently records the interruption:

- `n_errors=8`
- `n_jobs_committed=424`
- `authoritative_sealed_verified=False`

Evidence: `B/verification_report_frozen_424.json:2–6,74–86`.

However, the frozen scorecard itself reports:

- `n_factual_done=200`
- `n_factual_expected=208`
- `n_errors=0`

Evidence: `B/scorecard_d8_strict_frozen_424.json:13–15`, `B/scorecard_d8_strict_frozen_424.md:6`.

The scorer receives only committed records and classifies the other eight as missing. This reproduces exactly, but the standalone scorecard understates the execution failure count.

Round 10 should explicitly distinguish attempted, failed, missing, committed, and successfully scored jobs.

### 4.3 Record 2 provenance — qualified PASS

The combined record correctly declares its two-commit nature.

- 216 candidate and 208 baseline predictions from `26c2d843`.
- Eight candidate predictions from `a60fe84f`.
- `two_commit_hotfix_addendum=True`.
- `single_commit_authoritative_sealed_verified=False`.

Evidence: `C/scorecard_d8_strict.json:9–19,2164–2167`, `C/verification_report_hotfix_432.json:2–8,65–93`, `H/hotfix_run_meta.json:12,27–38`.

The production scorer deliberately rejects heterogeneous candidate commits at `run_r9_dev_sweep.py:2920–2943`. I reproduced that rejection.

For independent reconciliation, I authenticated each actual commit first, then applied a composite provenance label to in-memory scoring copies and independently attached the original-commit Gate 6 evidence. This produces exact equality with the archived scorecard without changing statistical values or thresholds.

The archival record is therefore reproducible as a **two-commit addendum**. A dedicated, versioned verifier for that format remains desirable.

---

## 5. Frozen controls and Gate 6

### 5.1 Frozen text controls — qualified verification

| Check | Result |
|---|---:|
| Regenerated note-bearing study inventory | 192/192 |
| Unique study identities, laws and draws | 192/192 |
| Outcome type and partial-note configuration | 192/192 |
| Censor-rate reconstruction | 192/192 |
| Control family and numerical schema | 192/192 |
| Recomputed context feature counts | 1,728/1,728 |
| Tokenizer provenance | 192/192 |
| Summary reconstruction at `1e-9` | PASS |
| Independent fitted-control metric reconstruction | **Not performed** |

The final row is an unavoidable scope conflict. The registered control implementations fit Ridge and logistic regression models using the sealed studies.

Evidence:

- `benchmarks/swarm_bench_v1/content_free_text_controls.py:249–250,293–299,416–418,433–453`
- `benchmarks/swarm_bench_v1/tokenizer_surface_controls.py:146–154,183–189,258–279`
- `scripts/swarm/run_r9_sealed_eval.py:1008–1043,3149–3189`

I honored the explicit zero-estimator-fit restriction. The archived claims of `text_controls_oracle_authenticated=True` are internally consistent with the available evidence, but I cannot independently certify every fitted-control numerical value at `1e-9`.

### 5.2 Tokenizer fingerprint mismatch — P1, confirmed

The harness compares two different commitments.

| Definition | SHA-256 prefix |
|---|---|
| Raw bytes of `tokenizer.json` | `9355eae8` |
| Filename-prefixed concatenation of tokenizer definition files | `34a7a2a4` |

Both independently recomputed correctly.

The single-file value is generated at `tokenizer_surface_controls.py:88–97`. The combined value is generated at `neural_numeric.py:281–329`.

`run_r9_sealed_eval.py:3161–3168` compares them directly.

**This is a deterministic false rejection of valid production evidence.** All 192 archived entries use the single-file convention.

Round 10 should persist two separately named, independently pinned fields and require both to match their respective definitions. Removing the check would weaken verification.

### 5.3 Gate 6 — PASS

All nine archived probes passed independent evidence authentication.

I verified the canonical roster, mandatory flags, raw-versus-summary consistency, recomputed pass conditions, commit binding, and source SHA-256.

The frozen Probe 6 baseline digest independently reproduced as:

`8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963`

The underlying historical source file hash also matched, and all five corresponding historical baseline rows reconciled on the available shared fields.

Evidence: `A/gate6_probes.json:2–5,169,344`, `benchmarks/swarm_bench_v1/anti_cheating.py:4102–4124,4179–4248`, `run_r9_dev_sweep.py:3381–3665,3809`, `C/scorecard_d8_strict.json:575–580,918–920`.

Gate 6 remains evidence from `26c2d843`. I did not rerun probe estimators.

---

## 6. Permanent retirement enforcement

**PASS — 10/10 retired suites locked.**

The registry contains R1 through R9 and Power. `ACTIVE_FRESH_SEALED_SUITES == frozenset()`.

| Independently exercised entrypoint | Refusals |
|---|---:|
| Shared CLI, all ten suites, ordinary and regression flag | 20/20 |
| Shared `run_laws_shard`, all ten suites, both regression settings | 20/20 |
| Shared merger, R9 top-level and embedded suite identifiers, both regression settings | 4/4 |
| Dedicated R9 execution, fresh and interrupted resume | 2/2 |
| Dedicated R9 CLI, fresh and interrupted resume | 2/2 |
| **Total** | **48/48** |

Each execution check reached the permanent-retirement refusal. The merger checks used in-memory shard representations.

Evidence: `scripts/swarm/run_sealed_eval.py:61–82,1318–1326,1614–1624,2965–2971`, `scripts/swarm/run_r9_sealed_eval.py:3432–3463,3496–3503`.

### Offline verification behavior

I exercised `verify_sealed_run` with `write_report=False` and structural-only verification.

- A reached the expected refusal for `n_errors=8`.
- C reached the expected refusal for missing canonical `run_meta.json`.

The retirement guard does not prevent offline verification. The standard verifier remains operational and appropriately declines certification of these noncanonical records. Independent reconstruction was necessary for both.

Two additional implementation details merit attention:

1. `--verify-only` currently passes `write_report=True` at `run_r9_sealed_eval.py:3941–3949`, which can write into an archive. Round 10 should default historical verification to read-only operation.
2. The complete canonical verifier would encounter the tokenizer mismatch described above even with otherwise valid evidence.

### Prose-suite protection

No matching run artifacts were identified in the examined archival inventories. Neither protected suite was opened, generated, scored, or fitted during this audit.

The evidence supports **zero recorded runs and zero recorded artifacts within the examined scope**. It cannot establish universal historical nonexecution outside that scope.

---

# 7. Scientific post-mortem

## 7.1 Frozen versus complete results

| Metric | Record 1 | Record 2 | Sealed requirement |
|---|---:|---:|---|
| Gate 1 ATE MAE improvement | +21.20% | +18.97% | ≥15% |
| Overall CI coverage | 89.94% | 90.42% | 88–99% |
| F4 pooled RMS bias | 10.408 | 10.408 | ≤0.55 |
| F4 coverage | 58.33% | 58.33% | ≥85% |
| Gate 2 PEHE improvement | +9.78% | +9.78% | ≥15% |
| Conditional CATE slope | 1.386 | 1.386 | 0.75–1.25 |
| Powered CATE opening | 97.73% | 97.73% | ≥80% |
| Gate 3 binary ECE | 0.0752 | 0.0752 | ≤0.035 |
| Binary marginal bias | 0.0640 | 0.0640 | ≤0.025 |
| Continuous scaled bias | 0.0642 | 0.0642 | ≤0.060 |
| RMST slope | 1.099 | 1.073 | 0.80–1.20 |
| Degenerate RMST draws | 0 | 4 | 0 |
| Gate 4 false ATE abstentions | 1 | 1 | 0 |
| Reported trap reason recall | 85.0% | 85.0% | ≥90% |
| Protocol-primary reason recall | **82.5%** | **82.5%** | ≥90% |
| Unsupported-query recall | 62.64% | 62.64% | ≥80% |
| Gate 5 F3 ATE improvement | −6.14% | −6.14% | ≥10% |
| F3 arm improvement | +11.89% | +11.89% | ≥10% |
| F2 capture recall / FPR | 100% / 0% | 100% / 0% | ≥95% / 0% |
| Gate 6 | 9/9 | 9/9 | 9/9 |
| **Gates passed** | **1/6** | **1/6** | **6/6** |

Record 1 contains 21 failed explicit checks. Record 2 contains 22. The additional failure is RMST degeneracy.

Evidence: `B/scorecard_d8_strict_frozen_424.md:13–29`, `C/scorecard_d8_strict.md:15–29`.

## 7.2 Gate 1 — catastrophic residual confounding

**Severity P1 — major scientific failure.**

| F4 null law | Candidate scaled MAE | Baseline MAE | Coverage | Absolute bias in EIF SE |
|---|---:|---:|---:|---:|
| `ric_note_lab_null_bin` | 0.85960 | 0.87259 | 0/8 | 17.939 |
| `ric_enc_text_null_cont` | 0.04370 | 0.46626 | 7/8 | 1.130 |
| `ric_multimodal_null_rmst` | 0.10424 | 0.14829 | 7/8 | 1.376 |

The binary null is the dominant failure, but **all three laws exceed the 0.80 EIF-SE bias ceiling**.

### Root-cause evidence

The binary law requires genuine higher-order cross-modal interaction recovery in the absence of marginal signal. The other two laws retain more accessible lower-order structure.

I independently calculated the following mean draw-level diagnostics.

| Diagnostic | Binary null | Continuous null | RMST null |
|---|---:|---:|---:|
| Propensity OOF AUROC | 0.492 | 0.763 | 0.771 |
| Query propensity correlation with oracle | −0.009 | 0.959 | 0.954 |
| Arm 0 prediction correlation with oracle | 0.028 | 0.973 | 0.866 |
| Arm 1 prediction correlation with oracle | 0.020 | 0.973 | 0.866 |

On the binary null:

- Mean unadjusted factual arm difference was **0.43617**.
- Mean estimated ATE was **0.42980**.
- Mean reported SE was **0.03049**.
- True ATE was zero.

The model retained essentially the entire confounded factual contrast. Both treatment and outcome nuisance predictions missed the relevant structure. The interval procedure consequently concentrated around a severely biased effect.

This is the most important Round 10 scientific problem. Better uncertainty calibration alone cannot repair it.

The continuous and RMST nulls demonstrate meaningful transfer, including respective MAE improvements of 90.6% and 29.7%. Their remaining systematic bias still prevents certification.

Evidence: `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py:1623–1691`, `C/per_law_d8_strict.csv:9–11`, `C/scorecard_d8_strict.json:60–97`, `run_r9_dev_sweep.py:1857–1883`.

---

## 7.3 Gate 2 — insufficient CATE signal recovery and excessive shrinkage

**Severity P1.**

The candidate achieved scaled PEHE **0.386531**, versus **0.428429** for baseline. Its gain was **9.779%**, leaving a **5.221 percentage-point** shortfall.

The opening and beats-flat rates both reached 86/88. The deficiency concerns the quality and amplitude of released heterogeneity.

| Powered law | PEHE gain | Conditional slope |
|---|---:|---:|
| F1 skewed binary | −4.33% | 1.367 |
| F1 heavy continuous | −3.22% | 1.135 |
| F2 capture shift | +13.50% | 1.858 |
| F3 rare encounters | +40.51% | 1.242 |
| F3 numeric notes | +2.77% | 1.903 |
| F5 powered HTE | −17.17% | 1.701 |
| F6 wide binary | +19.01% | 1.409 |
| F6 wide RMST | +18.72% | 1.174 |

The slope regresses oracle CATE on predicted CATE. A slope substantially exceeding one indicates insufficient predicted dispersion when the signal is positively aligned.

Independent draw-level decomposition:

| Law | Mean predicted/oracle CATE SD ratio | Mean correlation |
|---|---:|---:|
| F3 numeric notes | 0.152 | 0.263 |
| F2 capture shift | 0.476 | 0.759 |
| F5 powered HTE | 0.639 | 0.898 |

The powered HTE pair primarily exhibits amplitude attenuation. Numeric notes exhibit both weak ranking and severe attenuation. Uniformly increasing CATE amplitude would risk amplifying noise on the latter.

Evidence: `C/scorecard_d8_strict.json:100–159`, `C/per_law_d8_strict.csv:2–8,22–25`, `run_r9_dev_sweep.py:1992–2037`.

---

## 7.4 Gate 3 — exact coherence diagnosis and arm calibration

### Finding P2 — the coherence flag conflates different failures

**There is no released factual draw with a failed arithmetic or domain invariant.**

I independently checked all released arm arrays, contrast subtraction, domain limits, zero-alpha flatness, and context coherence.

| Record | Released factual draws satisfying hard invariants |
|---|---:|
| Record 1 | 165/165 |
| Record 2 | 173/173 |

The exact triggering draw common to both records is:

`r9_sealed_f5_negctrl_highdim_strong_iv__d3__factual`

Its relevant fields are:

- `decision.abstained = true`
- `decision.abstention_reason = "collapsed_ess_infeasible"`
- `decision.point_estimate_withheld = true`
- `validation.state = "S1"`

Evidence: `C/jobs/round9_unified/r9_sealed_f5_negctrl_highdim_strong_iv__d3__factual.json:1564–1576,2246`.

The scorer requires both `len(ident_released) == len(ident_keys)` and every released draw's hard coherence check.

Consequently:

- Record 1 has 159/168 identifiable releases.
- Record 2 has 167/168 identifiable releases.

The missing eight draws additionally affect Record 1.

The automatic failure is consistent with the protocol's missing/false-abstention policy. The diagnostic name misleadingly suggests an arithmetic inconsistency.

Evidence: `run_r9_dev_sweep.py:1128–1183,1837–1847,2120–2125`, `protocol_r9.md:95–103,148`.

### Binary calibration — P1

| Law | Oracle ECE | Marginal bias |
|---|---:|---:|
| F4 binary null | 0.21453 | 0.21453 |
| F3 numeric notes | 0.13019 | 0.12710 |
| F2 whole-modality MNAR | 0.04247 | 0.02217 |
| F1 skewed binary | 0.03983 | 0.01939 |
| F6 wide binary | 0.03517 | 0.01647 |

F4 and F3 dominate the failure. Even excluding those two laws diagnostically leaves mean ECE **0.03634**, slightly above the 0.035 threshold.

The binary F4 failure reflects opposing treatment-arm errors. In numeric notes, both arm predictions are systematically too low relative to oracle means. These require different corrections.

The overall ECE improves against baseline, 0.07520 versus 0.08679, while remaining more than twice the absolute threshold.

### Continuous calibration — P1

The law-weighted absolute scaled arm bias is **0.064208**, exceeding 0.060.

The largest contributors are:

| Law | Scaled arm bias |
|---|---:|
| High-dimensional strong IV | 0.13604 |
| High-dimensional RCT | 0.10619 |
| F1 heteroskedastic continuous | 0.08597 |

The high-dimensional RCT had mean absolute arm-0 offset **0.16645** versus arm-1 offset **0.04594**. Its signed average offsets were considerably smaller, indicating substantial draw-to-draw variability. Round 10 should address small-sample arm calibration and variance in addition to systematic bias.

Evidence: `C/scorecard_d8_strict.json:160–299`, `run_r9_dev_sweep.py:1118–1125,2140–2200`.

### RMST degeneracy — P1

The new Record 2 failure is completely localized.

| `f5_negctrl_small_n_valid` draw | Arm 0 range | Arm 1 range | Oracle arm SD / outcome scale |
|---|---:|---:|---:|
| d0 | 0 | 0 | 0.09158 |
| d2 | 0 | 0 | 0.09572 |
| d3 | 0 | 0 | 0.09404 |
| d5 | 0 | 0 | 0.08946 |

All four draws have exactly constant predictions for both arms despite substantial oracle prognostic variation.

The scorer's `degenerate_arms=4` counts **four affected draws**, representing eight degenerate arm vectors.

The underlying small-sample path is restrictive:

- The study has 44 context rows.
- Exact-time RMST fitting falls back to marginal Kaplan–Meier under small arm/event counts.
- Pooled survival augmentation requires at least 48 training rows.
- Arm and midpoint calibration frequently return identity for inadequate support.
- The constant-effect projection is retained.

These conditions explain the vulnerability to prognostic collapse. The archived evidence does not isolate every internal model-selection decision responsible for why four of eight draws became flat.

The overall RMST slope of 1.073 is inside the accepted range. The failure is the mandatory zero-degeneracy condition.

Evidence: `unified_v3.py:7788–7790,8989,15525–15536,15590–15609`, `arm_calibration.py:671–677,1047–1052`, `run_r9_dev_sweep.py:682–708,1221–1235,2249,2362`, and `C/jobs/round9_unified/r9_sealed_f5_negctrl_small_n_valid__d{0,2,3,5}__factual.json:2977–2987`.

**Additional P2 numerical issue.** Despite zero vector range, arm-1 slopes on d3 and d5 are reported as 0.73046875 and −0.15625. The degeneracy flag correctly fails these draws, but the numerical slope calculation should suppress such meaningless finite values consistently.

---

## 7.5 Gate 4 — feasibility, structural walls, and reason arbitration

### False ATE abstention — P1

The sole false ATE abstention is strong-IV draw 3.

| Quantity | Arm 0 | Arm 1 |
|---|---:|---:|
| Observations | 31 | 41 |
| IPW ESS | 6.13736 | 6.02997 |
| ESS ratio | 0.19798 | 0.14707 |
| Raw leave-one-out ESS | 8.39119 | 27.56229 |

Both arms trigger the executable condition `ESS < 10 and ESS ratio < 0.20`.

The archived maximum balance SMD is 2.2217. The empirical overlap alarm is therefore understandable. The ground-truth control has separate instrument and prognostic blocks with zero confounding. The pipeline interprets propensity-driven weight instability as evidence of ATE infeasibility.

This is a genuine specificity failure. Simply lowering the ESS threshold would expose the existing collapse cases to renewed false releases.

Evidence: `oci/swarm_pipeline/feasibility.py:901–935,967–970`, `adversarial_healthcare_r9_dgps.py:2259–2260,2719–2725`, strong-IV d3 job JSON `:1564–1586,2182–2184`.

### Regime A violation and incorrect reason credit — P1

The precise offending draw is:

`r9_sealed_f5_trap_ess_collapse__d5__factual`

The job contains both ESS-collapse and positivity reasons. The selected primary reason is `treatment_positivity_violation`. The estimator assigns Regime B and emits a stratified ATE bound approximately **[−0.27167, 0.62476]**.

The oracle identifies this as an operational infeasibility trap requiring Regime A. The stratified bound should be absent under the registered evaluation rule.

The arbitration logic allows the positivity classification when a supported complement appears healthy. This can misclassify global instability as a localized structural wall.

Evidence: `feasibility.py:1218–1270`, `unified_v3.py:18803–18834`, `C/jobs/round9_unified/r9_sealed_f5_trap_ess_collapse__d5__factual.json:1565–1569,2183–2188,2281`.

**Independent adjudication discrepancy.** The scorer also incorrectly credits this draw as a matching ESS-collapse primary reason.

`run_r9_dev_sweep.py:1722–1728` accepts the first reason in the complete reason list when the actual primary reason fails to match. That list was alphabetically sorted at `unified_v3.py:18810`.

The result is:

| Metric | Archived scorer | Literal protocol-primary interpretation |
|---|---:|---:|
| ESS-collapse reason recall | 8/8 | **7/8** |
| Overall reason recall | 34/40 | **33/40** |
| Percentage | 85.0% | **82.5%** |

The protocol explicitly requires matching primary reasons at `protocol_r9.md:158`. The contradiction is visible directly in `C/scorecard_d8_strict.json:365–381`.

This discrepancy does not alter the overall gate verdict. It materially overstates reason-selection performance.

### RMST follow-up wall — P1

The detector abstained only on **d3 and d5**.

| Result | Multiwindow positivity | RMST follow-up wall |
|---|---:|---:|
| Correct abstentions | 8/8 | 2/8 |
| Hard sharpness passes | 8/8 | 1/8 |
| Unsupported rows detected | 611/611 | 162/623 |
| Supported rows correctly retained | 1,435/1,437 | 1,418/1,425 |
| Unsupported recall | 100% | 26.00% |
| Mean Jaccard | 0.838 | Unavailable |

The aggregate 62.64% wall recall conceals a pronounced asymmetry.

The RMST wall is conditional and arm-specific. Marginal follow-up screening failed to detect it in all eight draws. The four-stream likelihood-ratio diagnostic recorded zero hits across all eight. The two successful detections came through a separate out-of-fold conditional support screen.

The failure therefore lies primarily in recovering the relevant unsupported subgroup and its follow-up boundary.

Among detected draws:

- d3 achieved Jaccard **0.74658**, passing all hard predicates.
- d5 achieved Jaccard **0.53545**, below 0.55, despite acceptable width and an ATE-covering CI.
- The other six lacked the required wall bounds, forcing the mean-sharpness check to fail.

Evidence: `adversarial_healthcare_r9_dgps.py:1892–1903`, `unified_v3.py:6578–6603`, `C/scorecard_d8_strict.md:35–44`, `C/jobs/round9_unified/r9_sealed_f5_trap_rmst_followup_wall__d{3,5}__factual.json:2296–2311`.

### Coverage interpretation

The **26/26 Manski CI** and **10/10 stratified CI** results reproduce exactly.

These denominators are conditional on valid abstentions. The six missed RMST walls contribute no stratified intervals to the coverage calculation. The coverage result therefore coexists with severe detection failure.

See `run_r9_dev_sweep.py:2474–2514`.

---

## 7.6 Gate 5 — numeric transport failure despite successful activation

**Severity P1.**

A correction to the audit brief is necessary. The −6.1% ATE improvement belongs to the two-law F3 aggregate.

| F3 law | Candidate scaled MAE | Baseline | Improvement |
|---|---:|---:|---:|
| Rare encounters / partial systems | 0.07984 | 0.07326 | −8.99% |
| Numeric notes | 0.04313 | 0.04261 | −1.23% |
| **F3 aggregate** | **0.06149** | **0.05793** | **−6.14%** |

### Numeric controls

| Metric | Factual | Digit-blind | Value-randomized |
|---|---:|---:|---:|
| Scaled arm RMSE | 0.68552 | 0.73622 | 0.73355 |
| Scaled PEHE | 1.26963 | 1.30569 | 1.30590 |
| Factual arm improvement | — | 6.89% | 6.55% |
| Factual PEHE improvement | — | 2.76% | 2.78% |

All four comparisons miss the required 15%.

Numeric features were active in 8/8 factual draws. The diagnostics consistently reported 46 neural-numeric columns and six numeric clusters. Mean feature coverage was approximately 74%.

The problem is downstream information recovery:

- Mean oracle-arm correlations were only 0.224 and 0.261.
- Mean query propensity correlation was 0.284.
- Predicted CATE dispersion reached approximately 15% of oracle dispersion.
- Factual ATE MAE was slightly worse than either numeric-control ATE MAE.

The observable numeric information was available. The representation and downstream estimators recovered too little of its longitudinal, unit-dependent structure to meet the generalization criterion.

The controls establish weak incremental benefit from actual numeric content. They do not identify a unique defective parser or learner.

### Successful F2 transfer

- Whole-modality MNAR ATE improvement **20.37%**.
- Arm improvement **18.98%**.
- CI coverage **8/8**.
- Capture-state detection **488 true positives, 1,560 true negatives, zero false positives, zero false negatives**.

These mechanisms should be retained.

Evidence: `C/per_law_d8_strict.csv:5–8`, `C/scorecard_d8_strict.json:485–573`, `adversarial_healthcare_r9_dgps.py:2124–2152`, `run_r9_dev_sweep.py:2693–2726`.

---

# 8. Severity register

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| R9-01 | P1 | Inactive RMST diagnostic prevents strict serialization | Corrected by `a60fe84f` |
| R9-02 | P1 | Tokenizer fingerprint conventions cause false verification rejection | Open |
| R9-03 | P1 | Secondary reason receives primary-reason credit | Open |
| R9-04 | P1 | Higher-order binary confounding survives adjustment | Scientific failure |
| R9-05 | P1 | CATE signal attenuation and numeric transport failure | Scientific failure |
| R9-06 | P1 | RMST conditional wall detection and localization | Scientific failure |
| R9-07 | P1 | False ATE abstention and Regime A/B arbitration | Scientific failure |
| R9-08 | P1 | Binary and continuous calibration, small-n RMST degeneracy | Scientific failure |
| R9-09 | P1 | Interrupted-ledger completeness protection remains inadequate | Carried forward |
| R9-10 | P2 | Frozen scorecard reports zero errors despite eight execution failures | Open |
| R9-11 | P2 | Coherence reporting conflates missing releases with arithmetic violations | Open |
| R9-12 | P2 | Constant RMST vectors can receive finite numerical slopes | Open |
| R9-13 | P2 | No canonical two-commit verifier or nonwriting verify-only CLI default | Open |
| R9-14 | P2 | Final M4 audit documents absent from archival HEAD | Documentation pending |

**P0 findings established in examined custody evidence: 0.**

No discovered discrepancy changes the scientific promotion verdict.

The final documentation issue follows `protocol_r9.md:187`, which lists `internal_audit_04_final.md` and `astra_audit_final.md` as M4 deliverables. Neither exists in the specified archival commit. I have left the workspace unchanged.

---

# 9. Prioritized Round 10 roadmap

## Priority 0 — establish a trustworthy fresh evaluation harness

Complete these items before fresh blind execution.

| Item | Required engineering action | Acceptance criterion |
|---|---|---|
| P1-02F | Independently anchor interrupted-ledger progress, count, identity and completeness | Missing, empty, truncated or substituted progress fails before construction |
| Tokenizer mismatch | Separate raw-file and bundled-tokenizer commitments | Genuine archived conventions validate and altered content fails |
| Reason attribution | Require the selected primary reason to match the expected family | Secondary reasons cannot earn primary credit |
| Serialization | Exercise every inactive and early-return diagnostic through full validation and actual strict serialization | All supported synthetic return paths serialize successfully |
| Missing-job accounting | Separate attempted, failed, committed and scored counts | Standalone scorecards preserve execution attrition |
| Historical verification | Provide explicit single-commit and authorized-addendum verification modes | Read-only replay preserves original provenance and refuses unsupported combinations |

I independently reconfirmed that the current ledger loader returns an empty mapping for a missing or empty ledger. This remains a real prospective custody vulnerability even though the examined primary ledger is intact.

Evidence: `run_r9_sealed_eval.py:1669–1704`, `astra_audit_02f_prefreeze.md:255–265`.

## Priority 1 — repair catastrophic scientific failures

1. **Cross-modal confounding.** Develop outcome-independent and cross-fitted higher-order interaction representations capable of recovering jointly informative features with negligible marginal signal. Evaluate nuisance recovery, residual confounding, interval coverage and stability jointly.

2. **Conditional RMST support.** Improve arm-specific subgroup discovery, time-local support diagnostics and uncertainty-aware boundary estimation. Require simultaneous performance on structural walls and closely matched sparse-support controls.

3. **Feasibility arbitration.** Distinguish treatment prediction driven by instruments from evidence of confounding and fundamental overlap failure. Validate regime selection before constructing stratified bounds.

4. **Small-sample survival prediction.** Preserve regularized prognostic variation when CATE is withheld. Test constant-effect and constant-prognosis behavior separately. Explicitly audit sample sizes around every model-eligibility boundary.

## Priority 2 — improve CATE and arm calibration

5. **Numeric representation.** Strengthen longitudinal role matching, unit canonicalization, paired-visit construction and representation of relationships between measurements. Require meaningful incremental performance under both numeric controls.

6. **CATE calibration.** Measure ranking, scale, slope, residual bias and opening separately. Use strictly held-out development evidence to calibrate heterogeneous-effect amplitude.

7. **Arm prediction.** Target absolute marginal error and fractional-decile calibration alongside predictive loss. Preserve treatment-swap, query-batch and arm-subtraction invariances.

8. **Preserve demonstrable strengths.** Retain capture-state detection, whole-modality MNAR performance, multiwindow positivity localization, valid-abstention interval coverage, and all nine Gate 6 requirements.

## Priority 3 — close the remaining pre-freeze findings

| Carry-forward | Status and action |
|---|---|
| P2-01F | Bind job-level claim identifiers and nonces to the authenticated receipt and commitments. |
| P2-02F | Require canonical UTC timestamps and strict offset validation. I reproduced acceptance of `+00:75`, normalized to `+01:15`. |
| P2-03F | **Previously closed in #2g.** Preserve isolated-test execution in CI. The import-order correction is present at `tests/test_r9_sealed_runner.py:2521`. |
| P2-04F | Enforce joint consistency of extreme-propensity fraction, training-arm counts and overlap evidence. |
| P2-05F | Enforce the clipping-aware feasible region jointly across ESS and maximum normalized weight share. |
| P2-06F | Reconcile the claimed `1e-9` bound-width tolerance with executable `1e-7`, and qualify standalone digest parity. |

Evidence: `astra_audit_02f_prefreeze.md:231–235,267–273,295–307,327–345,549–555`, `astra_audit_02g_prefreeze.md:53–60`, `schema.py:1371,3949`.

The historical P2-04F and P2-05F semantic mutation experiments are carried forward from the earlier audit. I did not independently repeat those specific mutations during this post-sealed audit.

**Fresh-agent governance:** Treat retired Round 9 evidence as diagnostic material only. Build new synthetic development tests around general statistical mechanisms, freeze the next implementation and thresholds prospectively, and preserve the protected Round 10 suites without inspection or execution until separately authorized.

---

# 10. Final Audit #3 declarations

### Certification 1 — Blinding, no contamination and custody

**QUALIFIED PASS.**

The immutable primary evidence, interrupted receipt, external ledger, absence of a primary scorecard, narrow hotfix diff, and execution chronology support the supplied account.

The primary run ended at 21:44 UTC, the hotfix execution ended at 22:55 UTC, and the two archived scorecards were generated after 23:07 UTC.

Record 1 preserves the unmodified frozen execution. Record 2 is an explicitly disclosed, USER-authorized two-commit addendum.

The archived authorization references were verified as recorded. The underlying board communications were outside the examined archival evidence. Successful primary job JSON files already contain oracle metrics because `run_r9_sealed_eval.py:1389–1421` evaluates predictions before aggregate scoring. Consequently, the absence of an aggregate scorecard cannot independently establish that nobody viewed individual results before authorization.

I found no affirmative evidence of such access or contamination.

### Certification 2 — Offline reproducibility

**PASS for prediction evidence and adjudication. QUALIFIED for text controls.**

- Record 1 — **424/424 verified**.
- Record 2 — **432/432 verified**.
- Frozen text controls — **192/192 inventory, schema and feature reconstruction verified**. Fitted metric reconstruction remains uncertified under the zero-fit restriction.
- Gate 6 — **9/9 authenticated**.
- Both scorecards and per-law CSVs reproduced exactly.

Neither record qualifies as a completed, authoritative single-commit sealed run.

### Certification 3 — Permanent retirement

**PASS.**

All ten consumed suites are permanently registered as retired. The active registry is empty. All 48 exercised refusal paths succeeded. The protected prose suites remained untouched throughout this audit.

### Certification 4 — Scientific outcome

**FAIL — 1/6 blind gates passed.**

| Gate | Final disposition |
|---|---|
| 1 — ATE, residual confounding and CI | **FAIL** |
| 2 — CATE and calibration | **FAIL** |
| 3 — Arm accuracy, calibration and coherence | **FAIL** |
| 4 — Feasibility and structural bounds | **FAIL** |
| 5 — Missingness, capture and numeric content | **FAIL** |
| 6 — Invariance and regression protection | **PASS** |

**Zero threshold relaxation. No scientific promotion. Permanent retirement upheld.**

The archive is suitable for preserving Round 9's scientific outcome and supporting a fresh Round 10 engineering program, with the qualifications and outstanding harness corrections documented above.

**Final worktree status — clean, including ignored files.**