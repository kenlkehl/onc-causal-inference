# Workspace Rules: Adversarial Causal Inference Lab

Standing invariants enforced in every session in this repository.

## 1. Sealed Benchmark & Leakage Lock
- **Never execute, sample, or inspect sealed data** for any suite in `RETIRED_CONSUMED_SEALED_SUITES` ([run_sealed_eval.py](scripts/swarm/run_sealed_eval.py)) or untouched `adv_r9_prose_sealed`.
- **Never touch active `adv_rN_sealed`** (`runs: 0`) until a machine-verifiable M3 authorization record binds unanimous approval (`honesty`, `auditor`, external `astra`), frozen commits/digests, prior-dev disposition, claim custody authority, and coordinator `[UNSEAL_AUTHORIZED]`.
- **Zero sealed-split disclosure:** Never write active `adv_rN_sealed` seeds, lexicons, templates, codes, units, sample sizes, or per-law diagnostics into implementor-visible docs, reports, or board posts.
- **Zero shortcuts or leakage:** No DGP-name/keyword/regex shortcuts; zero `benchmarks` imports in active/new `oci/` modules (only the 4 hash-pinned historical `benchmarks.swarm_bench_v1.schema` imports in the 5 frozen legacy V1/V2 files are grandfathered); exact `0.0` query-batch dependence (`pred(Q_single) == pred(Q_batch)[0]`); strictly fold-local nuisance, screening, and calibration fitting.

## 2. Production Default Safety & API Contract
- Keep `UnifiedCausalPipelineV35()` ([unified_v3.py](oci/swarm_pipeline/unified_v3.py)) on `V35_BASE` (exact default config digest) until a candidate passes blind sealed evaluation, authoritative offline verification, unanimous final audit, and explicit user promotion approval.
- Branch each round's candidate as an opt-in preset (existing: `round9_unified()`; prospective: `round10_unified()`).
- Current inference uses `fit_predict()`. Prospective zero-pickle (`pickle`/`copyreg` banned) `.fit()` / `.predict()` / `.save()` / `.load()` persistence is an outstanding deliverable; once implemented, verify parity, strict validation, zero raw training rows on disk, and bit-exact frozen `v2` golden tests before claiming production readiness.

## 3. Code & Freeze Hygiene
- **Zero `np.empty(` calls** (AST-verified) in active/new `oci/swarm_pipeline/` modules (leave the 5 hash-pinned legacy V1/V2 files untouched).
- Run Python with `PYTHONDONTWRITEBYTECODE=1` (pytest with `-p no:cacheprovider`); verify `0`-byte `git status --porcelain --ignored` pre- and post-audit on detached freeze worktrees.
- Verify `audit_estimator_source` ([anti_cheating.py](benchmarks/swarm_bench_v1/anti_cheating.py)) passes with `0` violations under Python 3.13 (`~/thisenv/bin/python`), with zero unauthorized edits to locked audit, adjudicator, or firewall files.
- Bound automated External Astra reviews to **2 cycles/milestone**; unresolved P0/P1 findings after Cycle 2 halt progression and escalate to the user. Any scoped M1 dev-only exception requires explicit human approval plus internal concurrence.

## 4. Compute & Endpoint Discipline
- **Zero idle cloud burn:** Immediately `STOP` GCP Spot VMs (e.g., `oci-r9-spot-cpu`, `us-central1-a`, project `profile-notes`) after SHA-256-verified artifact + external claim recovery, and confirm terminal `TERMINATED` status (fail nonzero if unconfirmed).
- **Drained endpoints banned:** Never route traffic to drained hosts (e.g., `sn4622130540`).
- **Approval-friendly remote execution:** SCP a unique static shell script and invoke `gcloud compute ssh ... --command="bash ~/..."` without `$(...)`, backticks, or `{}`.
- **Local compute & storage:** Pin BLAS/OpenMP/tokenizer threads to `1`, set `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`, use one parallelism axis (`n_fold_jobs=1` across studies OR single study with `n_fold_jobs=5`), keep authoritative checks CPU-only (`CUDA_VISIBLE_DEVICES=""`), and write outputs to `/data1` (NFS on `camus`, never `/tmp`).

## 5. Communication & Reporting Standard
- **Unambiguous metrics:** State error changes as `−X.X% error`, `+X.X% error`, or `0.0% error` (never ambiguous `+X% gain`).
- **Naive-reader reports:** Write self-contained user-facing reports with provenance, custody/verification disclosures, verified frozen-commit `file://` links, and zero agent-message-board jargon.

## 6. Adversarial Round Workflow Skill
- Load [.agents/skills/causal-round-iteration/SKILL.md](.agents/skills/causal-round-iteration/SKILL.md) whenever starting, running, auditing, freezing, or wrapping up an adversarial causal iteration round.
