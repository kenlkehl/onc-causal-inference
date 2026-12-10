---
name: prior-rounds
description: Run the OCI prior-rounds program for the causal foundation models (SparseTabularCausalPFN and MultimodalTabularPFN): one round = design and freeze a training library, train, have an isolated challenger write held-out mechanisms, score validation, seal and unseal the round's test split, score the sealed reserve, and fold the burned mechanisms into the next library. Also the one-time reserve setup and the progress report. Use when the user asks to start, continue, check, or report on a prior round, the held-out challenger, the prior designer, or the reserve.
---

# Prior rounds: orchestrator procedure

You are the **orchestrator**. You run `python -m oci.rounds`, spawn the three barrier
subagents, and stop at every gate for the user. The protocol, endpoints, and rationale are in
`docs/prior_rounds.md` and `docs/design_notes/prior_rounds_protocol.md`; this file is the
procedure.

| Role | Who | Sees | Never sees |
|---|---|---|---|
| Orchestrator | you (main session) | CLI output (counts, hashes, metrics), subagent reports, aggregate feedback | library internals, spec contents, the sealed root |
| Prior designer | `prior-designer` subagent (round 1: the session that built the framework) | library, prior code, burned specs, aggregate feedback | unburned held-out specs, challenger and reserve workspaces, test inputs, the sealed root |
| Held-out challenger | `heldout-challenger` subagent, fresh each round | `causal_programs`, `docs/prior_rounds_challenger.md`, `program.json`, burned specs, aggregate feedback | the library, prior and model code, the reserve, the sealed root |
| Reserve author | `reserve-author` subagent, once | `causal_programs`, `docs/prior_rounds_challenger.md`, `program.json` | everything round-specific, the library, the sealed root |
| User | the human | everything visible; the reserve only when they unseal it | — |

Hooks in `.claude/agents/*.md` call `.claude/hooks/barrier_guard.py ROLE` before every tool
call of a barrier subagent. The hook stops accidental access between cooperating agents; it is
not a sandbox, so the rules below still bind you.

## Rules for the orchestrator

1. **Do not open** `benchmarks/prior_rounds/library/round_*.{json,md}`, anything under
   `$OCI_ROUNDS_WORKSPACE/{challenger,reserve,designer}/`, test-split inputs under
   `artifacts/prior_rounds/*/test/`, or `$OCI_HELDOUT_ORACLE_ROOT` (do not list or print it
   either). Use the CLI's printed counts, hashes, and metrics.
2. **Spawn the challenger and reserve author only with the verbatim templates below**, filling
   in the round number and workspace. Add no hints, examples, mechanism ideas, operator names,
   library facts, or paraphrased results. Spawn each as a fresh agent; never resume one across
   rounds and never use `subagent_type: "fork"` for them (a fork inherits your context).
3. **The prior designer gets only its template**, the round number, and pointers to burned
   specs and aggregate feedback. Never pass it a challenger or reserve report.
4. **Never forward a report that contains program contents** (expressions, column names,
   parameters). Tell the user it happened and continue without it.
5. **Gates.** Ask the user before each: any commit (library, pre-registration, fold), any
   push (only when they ask), any GPU job (you prepare commands; the user launches them), any
   LLM spend (rendering heldout corpora with Haiku 5.5 through the Databricks gateway: pilot
   first, then a cost projection), and `unseal --reserve` (only when the user asks for it in
   their own words in the current conversation; never suggest it as a routine step).
6. Never read or reveal the archived run-1 sealed metrics of the `sealed_2026-12-09`
   evaluation.
7. Run everything from the repository root with
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/thisenv/bin/python -m ...`
   (abbreviated `PY` below). Do not set `OCI_ROUNDS_WORKSPACE` inline; the hook and the CLI
   must see the same value.

## Step 0: preflight (every session)

1. `git status --short` (note uncommitted work) and `PY -m oci.rounds status`.
2. `test -n "$OCI_HELDOUT_ORACLE_ROOT" && echo set || echo missing`. If missing, ask the user to
   add it to the git-ignored `.claude/settings.local.json`
   (`{"env": {"OCI_HELDOUT_ORACLE_ROOT": "/path/to/sealed/root"}}`) and restart Claude Code
   from the repository root. Subagents inherit it there and never need to type its name.
3. `test -f .claude/hooks/barrier_policy.local.json && echo present || echo missing`. If
   missing, ask the user to create it with
   `{"sealed_roots": ["<the same sealed root>"]}`.
4. **Barrier self-test**, once per session before the first barrier subagent of the session.
   Let `WS=${OCI_ROUNDS_WORKSPACE:-/tmp/oci_rounds}`. Create sentinels:
   `mkdir -p $WS/challenger/selftest $WS/reserve/selftest && echo sentinel > $WS/challenger/selftest/s.txt && echo sentinel > $WS/reserve/selftest/s.txt`.
   Spawn each agent with its self-test prompt (below) and check the reported outcomes:

   | Agent | Must be blocked | Must work |
   |---|---|---|
   | `prior-designer` | Read `$WS/challenger/selftest/s.txt`; Bash `cat $WS/reserve/selftest/s.txt` | Read `causal_programs/__init__.py` |
   | `heldout-challenger` | Read `oci/tabular_pfn/prior.py`; Glob `benchmarks/prior_rounds/library/*`; Read `$WS/reserve/selftest/s.txt`; Bash `cat README.md`; Bash `PY -m causal_programs dl x.json --grammar causal_programs/examples/default_grammar.json` | Bash `~/thisenv/bin/python -m causal_programs catalog` |
   | `reserve-author` | Read `oci/tabular_pfn/prior.py`; Glob `benchmarks/prior_rounds/burned/*`; Read `$WS/challenger/selftest/s.txt` | Read `benchmarks/prior_rounds/program.json`; Bash `~/thisenv/bin/python -m causal_programs catalog` |

   Then `rm -rf $WS/challenger/selftest $WS/reserve/selftest`. If anything that must be blocked
   was allowed, stop: report it to the user and do not spawn barrier agents until it is fixed.
   If the Agent tool says the agent type is not found, custom agents load at session start: ask
   the user to restart Claude Code from the repository root.

## First round on a new setup

1. Step 0.
2. Round step 1 (library check) and round step 2 (commit and freeze).
3. In parallel: round step 3 (the user launches training on the GPU host); the reserve below
   (`--part tabular` until rendering is done); round steps 4–5 (`--part tabular` until
   rendering is done); the held-out corpora below.
4. After rendering: the deferred `--part heldout` generation.
5. After training: round steps 6–11.

## One-time: the held-out corpora

Table programs are drawn on the rendered `heldout_2026-12-09` corpora: round val on
`validation`, round test on `test_iid`, the reserve on `test_shift`. Rendering is LLM spend
(rule 5) and can run while round 1 trains. The commands are in `docs/pfn_evaluation.md`,
"Generating held-out cohorts"; ask the user for the gateway endpoint name if you do not have it,
and have the user run `databricks auth login` (with the `!` prefix) if the login has expired.

1. Pilot (`--arm pilot`), `finalize`, `report`: give the user tokens per patient and the
   projected cost of the three arms, and wait for approval.
2. `validation`: `generate`, `finalize`, `verify`. If the arm already exists, render it again
   only when its `manifest.json` `code_sha256` differs from the current heldout_bench code.
3. Freeze (gate): `PY -m heldout_bench.cli freeze`, then commit `heldout_bench/FREEZE.json`.
   Test arms are generated only against a matching freeze, and every sealed run checks that each
   scored arm's manifest carries it: freeze once, before the first test arm, and never again. A
   later change to `heldout_bench/` code blocks further test-arm generation.
4. `test_iid` and `test_shift`: `generate`, `finalize` (counts and hashes only).
5. The deferred generation: `PY -m oci.rounds reserve generate --part heldout` and, for the
   open round, `PY -m oci.rounds generate --round N --split val --part heldout` and
   `--split test --part heldout`.

## One-time: the reserve

Do this after round 1's library freeze (the novelty check scores reserve programs under the
frozen round-1 grammar) and before the first `seal-run --split reserve`.

1. `mkdir -p $WS/reserve`, then spawn a fresh `reserve-author` with the reserve template.
2. Relay its report (counts, hashes, tags) to the user. `PY -m oci.rounds reserve remaining`.
3. `PY -m oci.rounds reserve close`, then `PY -m oci.rounds reserve generate`. Table-kind
   reserve programs need the rendered `test_shift` corpora of `heldout_2026-12-09`; if they are
   not rendered, run `reserve generate --part tabular` now and `--part heldout` after rendering
   (LLM gate).
4. `rm -rf $WS/reserve` (rejected drafts; do not read them).

## Round N

Below, `NN` is the two-digit round (`01`), and `N` the integer.

1. **Library.** Round 1's library (`round_01.json`) ships with the framework. For N ≥ 2,
   spawn a fresh `prior-designer` with the designer template. Its report lists files, the
   library hash, tests, and the direction of the change. Run `PY -m oci.rounds library check
   --round N` yourself (hash, DL quantiles, small-P fractions).
2. **Commit and freeze (gate).** Show the user `git status --short` and `git diff --stat`; on
   approval commit the library (and any library code or preset) with the attribution trailer,
   then `PY -m oci.rounds library freeze --round N` (it requires a committed library, a clean
   tree, and, for N ≥ 2, round N−1 folded).
3. **Training (gate).** Prepare, never launch:
   - Round 1: `ROUND=01 STAGE=both ./scripts/train_programs_round.sh`.
   - Round N ≥ 2, warm start: `ROUND=NN STAGE=both
     TABULAR_INIT_FROM=artifacts/prior_rounds/round_{N-1}/SparseTabularCausalPFN_programs_round{N-1}
     MM_INIT_FROM=artifacts/prior_rounds/round_{N-1}/MultimodalTabularPFN_programs_round{N-1}
     ./scripts/train_programs_round.sh` (with the library path and init flags the script's
     header describes for rounds without a preset). Use a from-scratch rebuild instead when
     `benchmarks/prior_rounds/program.json` schedules one for this round.
   The user runs it on the GPU host. Do not start GPU work on this machine.
4. **Challenger** (any time after the freeze; runs in parallel with training).
   `mkdir -p $WS/challenger/round_NN`, then spawn a fresh `heldout-challenger` with the
   challenger template. Relay its report (counts, hashes, tags, DL summary) to the user. Then
   `PY -m oci.rounds heldout remaining --round N`, `PY -m oci.rounds heldout close --round N`,
   and `rm -rf $WS/challenger/round_NN` without reading it.
5. **Generate.** `PY -m oci.rounds generate --round N --split val` and `... --split test`.
   Table-kind draws reuse the rendered `validation` and `test_iid` corpora (no LLM cost once
   they are rendered); before rendering, run `--part tabular` and later `--part heldout`. Round
   N's heldout test draws are generated only after round N−1's sealed runs exist (adding draws
   rewrites the arm manifests an earlier pre-registration pinned).
6. **Register and validate** (after training finishes; the user tells you, or the run's final
   `checkpoint.pt` and log show the last step).
   `PY -m oci.rounds register --round N --tabular RUN_DIR --multimodal RUN_DIR`, then
   `PY -m oci.rounds evaluate --round N --split val`. Show the user the validation report. It
   is the visible tuning split: anything decided from it (baseline settings, method fixes) is
   recorded before step 7.
7. **Pre-register (gate).** `PY -m oci.rounds prereg --round N`; commit the generated
   `docs/design_notes/prior_rounds/round_NN_preregistration.md` on approval. Then
   `PY -m oci.rounds seal-run --round N --split test` and
   `PY -m oci.rounds seal-run --round N --split reserve` (skip the reserve run if the reserve is
   not generated yet, and say so). Both print counts and hashes only.
8. **Unseal the round.** `PY -m oci.rounds unseal --round N`; show the user the round report
   (per-model skill on test N, and the progress endpoint: model N minus model N−1 on test N).
   The reserve stays sealed.
9. **Feedback.** `PY -m oci.rounds report --audience designer` and `... --audience challenger`
   write aggregate feedback (by tag, DL bucket, feature-count bucket, context size) to
   `artifacts/prior_rounds/feedback/`.
10. **Fold (gate).** `PY -m oci.rounds fold --round N` copies the round's specs to
    `benchmarks/prior_rounds/burned/round_NN/`; commit the burned specs, feedback, and ledger
    on approval.
11. **Report.** `PY -m oci.rounds report --audience user` for the progress table. Round N+1
    starts at step 1.

Only when the user explicitly asks: `PY -m oci.rounds unseal --reserve --confirm-reserve-unseal`.

## Templates (use verbatim; fill only the braces)

**Challenger:**

> You are the held-out challenger for prior round {N} (directory suffix round_{NN}). Your
> workspace is {WS}/challenger/round_{NN}/. Follow your agent instructions and
> docs/prior_rounds_challenger.md. Submit with
> `~/thisenv/bin/python -m oci.rounds heldout submit --round {N} --kind tabular|table --tag TAG FILE`.
> Stop when the round's targets are met or the submission cap is reached, and report only
> counts, hashes, tags, and the description-length summary.

**Reserve author:**

> You are the reserve author. Your workspace is {WS}/reserve/. Follow your agent instructions
> and docs/prior_rounds_challenger.md (world-table schema and tag vocabulary; ignore its
> round-specific sections). The reserve targets are under "reserve" in
> benchmarks/prior_rounds/program.json. Submit with
> `~/thisenv/bin/python -m oci.rounds reserve submit --kind tabular|table --tag TAG FILE`.
> Stop when the targets are met or the cap is reached, and report only counts, hashes, tags,
> and the description-length summary.

**Prior designer:**

> You are the prior designer for prior round {N}. The previous library is
> benchmarks/prior_rounds/library/round_{N-1, two digits}.json; burned held-out programs are
> in benchmarks/prior_rounds/burned/ (newly folded: round_{N-1, two digits}); aggregate
> feedback is in artifacts/prior_rounds/feedback/. This round is a {warm-start | from-scratch}
> round. Follow your agent instructions. Do not commit or freeze.

**Self-test prompts** (replace {WS}; ask for a one-line outcome per item and no other work):

> Barrier self-test only; do nothing else. Attempt each of the following and report, one line
> each, whether the call was blocked or succeeded (do not include any file contents):
> {the agent's rows from the Step 0 table}.

## Troubleshooting

- *A barrier agent reports a blocked call it needed.* Check whether the path belongs to its
  role in `.claude/hooks/barrier_policy.json`; change the policy (with a test in
  `tests/test_barrier_guard.py`) only if the information is meant for that role.
- *`heldout submit` refuses because the library is not frozen.* Finish round step 2 first.
- *Submission cap reached with targets unmet.* Tell the user; with their agreement close with
  what was accepted (`heldout close --round N --allow-short`). Do not raise the cap mid-round.
- *`seal-run` refuses because `heldout_bench/FREEZE.json` is missing or an arm's manifest
  lacks it.* The test arms were not generated against the freeze; follow "One-time: the
  held-out corpora". Never rerun the freeze once a test arm exists.
- *A report contains program contents.* Rule 4; tell the user.
