# Workspace Rules: Adversarial Causal Inference Lab

Standing invariants enforced in every session in this repository.

## 1. Sealed Benchmark & Leakage Lock
- **Never execute, sample, or inspect sealed data** for any suite in `RETIRED_CONSUMED_SEALED_SUITES` (`11/11` permanently locked: `adv_r1_sealed`..`adv_r10_sealed` + `adv_power_sealed` in [run_sealed_eval.py](scripts/swarm/run_sealed_eval.py)) or untouched `adv_r9_prose_sealed`.
- **Never touch active `adv_rN_sealed`** (`runs: 0`) until a machine-verifiable M3 authorization record binds unanimous approval (`honesty`, `auditor`, external `astra`), frozen commits/digests, prior-dev disposition, claim custody authority, and coordinator `[UNSEAL_AUTHORIZED]`.
- **Zero sealed-split disclosure:** Never write active `adv_rN_sealed` seeds, lexicons, templates, codes, units, sample sizes, or per-law diagnostics into implementor-visible docs, reports, or board posts.
- **Zero shortcuts or leakage:** No DGP-name/keyword/regex shortcuts; zero `benchmarks` imports in active/new `oci/` modules (only the 4 hash-pinned historical `benchmarks.swarm_bench_v1.schema` imports in the 5 frozen legacy V1/V2 files are grandfathered); exact `0.0` query-batch dependence (`pred(Q_single) == pred(Q_batch)[0]`); strictly fold-local nuisance, screening, and calibration fitting.

## 2. Production Default Safety, API Contract & Promotion Ratchet
- **Active Production Default:** `UnifiedCausalPipelineV35()` ([unified_v3.py](oci/swarm_pipeline/unified_v3.py)) defaults to promoted **`round10_unified`** (`c05f6421...`, [promotion_auth_r10.json](docs/swarm/round10/promotion_auth_r10.json)); **`v35_base()`** (`3cd5d3d6...`) and **`round9_unified()`** (`dfc0b8e1...`) remain named archival presets with bit-exact `5a8fd576` parity.
- **Safety-Floor + Blind-Dominance Ratchet:** Keep the active default unchanged during M1–M3 development by branching each round as an opt-in classmethod (e.g., `round11_unified()`). After blind one-shot `adv_rN_sealed`, permanent suite retirement, and Final Audit #4 closure, promote the candidate to become the new default (preserving prior champions + `v35_base()`) whenever it clears:
  1. **Hard Safety Floors:** verified blind sealed run (`authoritative_sealed_verified == True` or verified hash-chain/NPZ closure), Gate 6 (`9/9` invariances + Probe 6 + companion attestations), `0` open leakage/cheating P0s, zero catastrophic false-abstention / contract / prior-`*_dev` regressions vs current default, permanent retirement, and Final Audit #4 closure.
  2. **Clear Blind-Sealed Dominance + Explicit Human Sign-Off:** materially outperforms the current default across core blind metrics (ATE MAE, CI coverage, PEHE, arm calibration, trap recall) AND receives explicit human approval in `docs/swarm/round<N>/promotion_auth_r<N>.json`. Unsolved stretch checks carry forward as Round `N+1` seeds.
- **Verified Production APIs:** Transductive `fit_predict()` and zero-pickle (`pickle`/`copyreg` banned) inductive `.fit()` / `.predict()` / `.save()` / `.load()` + `compute_saved_state_digest()` are shipped and verified (pin `expected_digest` for untrusted interchange; preserve parity, strict validation, zero raw training rows on disk, and bit-exact frozen `v2` golden tests).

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
