# Workspace Rules: Adversarial Causal Inference Lab

Standing invariants enforced in every session in this repository.

## 1. Sealed Benchmark & Leakage Lock
- **Never execute, sample, or inspect sealed data** for any suite in `RETIRED_CONSUMED_SEALED_SUITES` ([run_sealed_eval.py](scripts/swarm/run_sealed_eval.py)) or the untouched `adv_r9_prose_sealed` suite.
- **Never touch the active round's `adv_rN_sealed`** (`runs: 0`) until unanimous M3 Pre-Freeze unseal approval (`honesty`, `auditor`, external `astra`) and coordinator `[UNSEAL_AUTHORIZED]`.
- **Zero sealed-split disclosure:** Never write active `adv_rN_sealed` seeds, lexicons, templates, codes, units, sample sizes, or per-law diagnostics into implementor-visible docs or board posts.
- **Zero shortcuts or leakage:** No DGP-name/keyword/regex shortcuts, no `benchmarks` imports inside `oci/`, exact `0.0` query-batch dependence (`pred(Q_single) == pred(Q_batch)[0]`), and strictly fold-local nuisance, screening, and calibration fitting.

## 2. Production Default Safety & Serialization Parity
- Keep `UnifiedCausalPipelineV35()` ([unified_v3.py](oci/swarm_pipeline/unified_v3.py)) on `V35_BASE` (all round opt-in flags `False`, `encounter_mode=None`/`"off"`) until a candidate passes its blind sealed suite and promotion is explicitly approved.
- Branch each round's candidate as an opt-in classmethod preset (e.g., `round10_unified()`).
- Maintain zero-pickle (`pickle`/`copyreg` banned) `.fit()` / `.predict()` / `.save()` / `.load()` parity alongside `fit_predict()`, writing no raw training rows to disk.

## 3. Code & Freeze Hygiene
- **Zero `np.empty(`** in active or new `oci/swarm_pipeline/` modules (leave the 5 frozen legacy V1/V2 modules untouched).
- Always run Python with `PYTHONDONTWRITEBYTECODE=1` (and pytest with `-p no:cacheprovider`); verify `0`-byte `git status --porcelain --ignored` on freeze worktrees.
- Verify `audit_estimator_source` ([anti_cheating.py](benchmarks/swarm_bench_v1/anti_cheating.py)) passes with `0` violations under Python 3.13 (`~/thisenv/bin/python`), with zero unauthorized edits to locked audit or firewall files.

## 4. Compute & Endpoint Discipline
- **Zero idle cloud burn:** Immediately `STOP` (or delete) GCP Spot VMs (e.g., `oci-r9-spot-cpu`, `us-central1-a`, project `profile-notes`) after pulling artifacts and confirm status `TERMINATED`.
- **Drained endpoints banned:** Never route traffic to drained hosts (e.g., `sn4622130540`).
- **Approval-friendly remote execution:** SCP a static shell script and invoke `gcloud compute ssh ... --command="bash ..."` without `$(...)`, backticks, or `{}`.
- **Local `camus` burst:** Prefer `camus` local multi-CPU/GPU burst when running on `camus`. Pin BLAS/OpenMP/tokenizer threads to `1`, use one parallelism axis (`n_fold_jobs=1` across studies OR single study with `n_fold_jobs=5`), and write outputs to `/data1` (never `/tmp`).

## 5. Communication & Reporting Standard
- **Unambiguous metrics:** Always state error changes as `−X% error` or `+X% error` — never ambiguous `+X% gain`.
- **Naive-reader reports:** Write user-facing reports for a technically educated reader new to this repo: pipeline overview, component walkthrough, verified clickable `file://` links, and zero agent-message-board jargon.

## 6. Adversarial Round Workflow Skill
- Load [.agents/skills/causal-round-iteration/SKILL.md](.agents/skills/causal-round-iteration/SKILL.md) whenever starting, running, auditing, freezing, or wrapping up an adversarial causal iteration round.
