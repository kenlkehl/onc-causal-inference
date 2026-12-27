# Astra — Delta Re-Audit #2g (Milestone 3g)

**Audited HEAD** `2ee0459d6cdffd93793263d900e1bd4c3f90a820`  
**Frozen estimator** `de812e63c16080665e4b991f292b1c42bdcb970b`

## 1. Delta scope and custody — PASS

| Independent verification | Result |
|---|---|
| Exact requested HEAD | PASS |
| Git status including ignored files, before and after | Empty |
| Eight-file delta | Exact match |
| Frozen `oci/` and `benchmarks/` diff | 0 bytes |
| Both frozen Git subtree identities | MATCH |
| `d8_strict` thresholds | Unchanged |
| Shared live provenance | `(True, 'ok')` |
| Dedicated live provenance with all required checks | `(True, 'ok')` |
| External one-shot claim directory | Absent |
| Recorded R9 sealed executions | 0 |
| Recorded R9 prose sealed executions | 0 |

**Independently recomputed `worktree_content_sha256`**

```text
80015dd5b92d3588979bd3482e1e378d0529cc90345687ccfb3cd14386f40b09
```

The documented `a58af107…` commitment correctly identifies parent `682cdcce`. The subsequent commit changes only three governance documents.

## 2. P1-01F — CLOSED

Both runner helpers now implement the estimator’s normalized RMST horizon convention. The finite, positive horizon guards fail closed.

Independent end-to-end synthetic producer replay using `UnifiedCausalPipelineV35.round9_unified()` reproduced the prior regression and verified its correction.

| Synthetic horizon | Previous runners | Current dev | Current dedicated |
|---|---|---|---|
| `1e-30` | REJECT | PASS | PASS |
| `1e-14` | REJECT | PASS | PASS |
| `1e-12` | REJECT | PASS | PASS |
| `1e-10` | PASS | PASS | PASS |
| `1e-6`, event at `H − 5e-13` | REJECT | PASS | PASS |
| `1.0` | PASS | PASS | PASS |
| `1000.0` | PASS | PASS | PASS |

All seven predictions retained valid strict v3 digests and normalized Manski bounds `[-0.5, 0.5]`.

Additional verification passed for 140 boundary observations per runner and seven invalid or missing horizon cases per runner.

**160-row demotion fixture.** Both runners’ reconstructed bounds passed full validation using the original two-fold configuration across all seven horizons. The dev adjudicator explicitly supplies five folds and rejects two-fold provenance identically in both revisions. Regenerating bounds from the same observations with five folds passed both production entry points across all seven horizons. This pre-existing fold-count check introduces no delta regression.

Evidence — `run_r9_dev_sweep.py:256–277,903–930`, `run_r9_sealed_eval.py:1141–1201`, `unified_v3.py:16674–16682`, `stratified_bounds.py:1057–1085`, `schema.py:564–582`.

## 3. Regression tests and governance — PASS

| Verification | Result |
|---|---|
| Combined runner and adjudicator pytest | **34/34 passed** |
| Isolated P2-03F custody regression | **1/1 passed** |
| P2-07F historical M1j wording | **CLOSED** |
| Internal audit §9 SHA-256 commitments | 6/6 matched |
| `honesty_r9.md` commitments | 48/48 reconciled |
| Honesty guard Entry 44 commitments | 3/3 matched |

All eight historical M1j file hashes match `c8370880`. The revised wording correctly distinguishes historical commitments from subsequent changes. Unchanged historical manifest commitments were reconciled against prior certified records within the targeted delta scope.

No protected-suite estimator fits or unsealing occurred. The frozen workspace and live claim registry remained untouched.

## 4. Final determinations

### Determination A — Category A technical readiness

| Severity | Open defects |
|---|---:|
| P0 | **0** |
| P1 | **0** |
| P2 | **0** |

**P1-01F is CLOSED.** Zero new estimator bugs, leakage findings, or valid-producer regressions identified.

### Determination B — Overall Gate 3 authorization

Both USER Sign-Off Authority directives remain recognized.

- **#1144** — Development-only Gate 3 governance exception.
- **#1185** — Capped-audit rule accepting remaining Category B items for Round 10 tracking.

Category A is clear and custody is spotless. Astra approves the single authorized unsealing of `adv_r9_sealed` at the audited HEAD, subject to the documented coordinator execution controls.

# [APPROVED: R9_SEALED_UNSEAL]