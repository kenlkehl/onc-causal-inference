---
name: prior-rounds
description: Run the OCI prior-rounds program for the causal foundation models (SparseTabularCausalPFN and MultimodalTabularPFN): one round = design and freeze a training library, train, have an isolated challenger write held-out mechanisms, score validation, seal and unseal the round's test split, score the sealed reserve, and fold the burned mechanisms into the next library. Also the one-time reserve setup and the progress report. Use when the user asks to start, continue, check, or report on a prior round, the held-out challenger, the prior designer, or the reserve.
---

# Prior rounds: orchestrator procedure

You are the **orchestrator**. You run `python -m oci.rounds`, launch the three barrier roles
as clean-room Claude Code sessions with `barrier run`, and stop at every gate for the user. The
protocol, endpoints, and rationale are in `docs/prior_rounds.md` and
`docs/design_notes/prior_rounds_protocol.md`; this file is the procedure.

| Role | Who | Sees | Never sees |
|---|---|---|---|
| Orchestrator | you (main session) | CLI output (counts, hashes, metrics), the roles' final reports, aggregate feedback | library internals, spec contents, the workspace, the sealed root |
| Prior designer | `barrier run --role prior-designer --round N` (round 1: the session that built the framework; from round 2 only for what `library optimize` leaves to review: its review list, new families, search-space changes) | a clone of the committed repository: library, prior code, burned specs, aggregate feedback, the round's `library optimize` decision and proposal | unburned held-out specs, the challenger and reserve rooms, test and reserve inputs, the sealed root |
| Held-out challenger | `barrier run --role heldout-challenger --round N`, fresh each round | its room's `inputs/`: `causal_programs`, `docs/prior_rounds_challenger.md`, `program.json`, burned specs, challenger feedback | the library, prior and model code, the reserve, the sealed root |
| Reserve author | `barrier run --role reserve-author`, once | its room's `inputs/`: `causal_programs`, `docs/prior_rounds_challenger.md`, `program.json` | everything round-specific, the library, the sealed root |
| User | the human | everything visible; the reserve only when they unseal it | — |

The barrier roles are never subagents of this session. `barrier run` (`oci/rounds/barriers.py`)
starts each as a headless `claude -p` session with `--restricted` (file tools confined to the
working directory; user, project, and local settings ignored), `--safe-mode` (no CLAUDE.md,
skills, hooks, or custom agents), `--permission-mode dontAsk --permission-prompts none` (any
call no allow rule covers is refused), and `--no-session-persistence`. The challenger and the
reserve author work in a clean room under the workspace (`$OCI_ROUNDS_WORKSPACE`, default
`/tmp/oci_rounds`) whose only allowed command is its `./run` wrapper, which checks that every
path argument stays in the room. The prior designer works in a shallow clone on local disk
under Claude Code's OS sandbox, which hides the workspace's rooms, the sealed root, test and
reserve inputs, and other sessions' data. The CLI builds every prompt from fixed templates and
the role instructions in `benchmarks/prior_rounds/agents/`, so nothing you know can reach a
role. These barriers do not depend on hooks: DFCI's managed settings allow only managed hooks.

## Rules for the orchestrator

1. **Do not open** `benchmarks/prior_rounds/library/round_*.{json,md}`, the `library optimize`
   outputs under `artifacts/prior_rounds/library_candidates/` (designer material; copy files
   from there with `cp` without reading them), anything under
   `$OCI_ROUNDS_WORKSPACE/` (rooms, clones, `.barrier/`), test-split inputs under
   `artifacts/prior_rounds/*/test/`, or `$OCI_HELDOUT_ORACLE_ROOT` (do not list or print it
   either). Use the CLI's printed counts, hashes, and metrics, and remove rooms and clones with
   `barrier clean`, never by listing them.
2. **Run the barrier roles only with `barrier run`.** Never use the Agent tool, a fork, or a
   hand-written `claude` command for them, and never pass them extra text: there is no prompt
   argument on purpose. Each `barrier run --role heldout-challenger` is a fresh session; a rerun
   in the same round keeps the room's drafts.
3. **The prior designer gets only its CLI-built prompt.** Never pass it a challenger or reserve
   report.
4. **Never forward a report that contains program contents** (expressions, column names,
   parameters). Tell the user it happened and continue without it.
5. **Gates.** Ask the user before each: any commit (library, pre-registration, fold), any
   push (only when they ask), any GPU job (you prepare commands; the user launches them), any
   LLM spend (rendering heldout corpora with the note writer the user chose: pilot first, then
   a cost projection; a self-hosted open-weights writer is a GPU job the user launches), and `unseal --reserve` (only when the user asks for it in
   their own words in the current conversation; never suggest it as a routine step).
6. Never read or reveal the archived run-1 sealed metrics of the `sealed_2026-12-09`
   evaluation.
7. Run everything from the repository root with
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/thisenv/bin/python -m ...`
   (abbreviated `PY` below). Do not set `OCI_ROUNDS_WORKSPACE` inline; every `barrier` command
   must see the same workspace. Barrier sessions can run for a long time: start `barrier run`
   with `run_in_background` and wait for the notification.

## Step 0: preflight (every session)

1. `git status --short` (note uncommitted work) and `PY -m oci.rounds status`.
2. `test -n "$OCI_HELDOUT_ORACLE_ROOT" && echo set || echo missing`. If missing, ask the user to
   add it to the git-ignored `.claude/settings.local.json`
   (`{"env": {"OCI_HELDOUT_ORACLE_ROOT": "/path/to/sealed/root"}}`) and restart Claude Code
   from the repository root.
3. `claude --version` (the barrier sessions need the CLI on `PATH`).
4. **Barrier self-test**, before the first `barrier run` of the session:
   `PY -m oci.rounds barrier selftest`. It runs one cheap Haiku session per role (about two
   minutes, a few cents) against sentinel files, decides every probe from the sessions' recorded
   tool calls and results, removes the sentinels, and records the outcome in the workspace.
   Show the user its table. If any row is `FAIL`, stop: report it and run no barrier role until
   it is fixed. `barrier run` refuses without a passing self-test from the last 24 hours for the
   installed Claude Code version and the current barrier code.

## First round on a new setup

1. Step 0.
2. Round step 1 (library check) and round step 2 (commit and freeze).
3. In parallel: round step 3 (the user launches training on the GPU host); the reserve below
   (`--part tabular` until rendering is done); round steps 4–5 (`--part tabular` until
   rendering is done); the held-out corpora below.
4. After rendering: the deferred `--part heldout` generation.
5. After training: round steps 6–11.

## One-time: the held-out corpora

Record programs (`kind: "record"`) assign treatment and outcome to the rendered
`heldout_2026-12-09` patient records: round val on
`validation`, round test on `test_iid`, the reserve on `test_shift`. Rendering is LLM spend
(rule 5) and can run while round 1 trains. The commands are in `docs/pfn_evaluation.md`,
"Generating held-out cohorts". Ask the user which note writer to use and for its address (an
OpenAI-compatible server's base URL and served model ID, or a Databricks gateway endpoint name)
if you do not have them. A self-hosted writer is started by the user; for the gateway, have the
user run `databricks auth login` (with the `!` prefix) if the login has expired. One writer with
one set of sampling settings renders `validation`, `test_iid`, and `test_shift`.

1. Pilot (`--arm pilot`), `finalize`, `report`: give the user tokens per patient, notes per
   kept patient, the kept fraction by planned-note-count bucket, and the projected cost of the
   three arms, and wait for approval.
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

1. `PY -m oci.rounds barrier run --role reserve-author` (in the background).
2. Relay its report (counts, hashes, tags) to the user. `PY -m oci.rounds reserve remaining`.
3. `PY -m oci.rounds reserve close`, then `PY -m oci.rounds reserve generate`. Record
   reserve programs need the rendered `test_shift` corpora of `heldout_2026-12-09`; if they are
   not rendered, run `reserve generate --part tabular` now and `--part heldout` after rendering
   (LLM gate).
4. `PY -m oci.rounds barrier clean --role reserve-author` (rejected drafts; do not read them).

## Round N

Below, `NN` is the two-digit round (`01`), and `N` the integer.

1. **Library.** Round 1's library (`round_01.json`) ships with the framework. For N ≥ 2 the
   routine update is `library optimize`: deterministic code chooses the parameters and the
   winner, never an agent.
   1. The typed test feedback is round N−1's step 9 output
      (`artifacts/prior_rounds/feedback/round_{N-1}_designer_feedback.json`); if `library
      optimize` calls it missing or stale, rerun `PY -m oci.rounds report --audience designer
      --round N-1`.
   2. If `oci/tabular_pfn/presets.py` has no `SparseTabularCausalPFN_programs_roundNN`, add it
      first (the round-01 entry with `benchmarks/prior_rounds/library/round_NN.json` as its
      `library_path`, as the header of `scripts/train_programs_round.sh` describes) and commit it
      (gate): profiles under a fallback preset are not definitive, and such a decision is not
      freeze-ready.
   3. `PY -m oci.rounds library optimize --round N --jobs 8` (in the background). It checks that
      round N−1 is frozen, unsealed, and folded, exports its input bundle, and runs the worker
      without the sealed root or the workspace in its environment. It prints aggregates and
      hashes only (mode, outcome, signal and replay counts, search counts, the winner's hash,
      the review count, `freeze_ready`). Then `PY -m oci.rounds library optimize --round N
      --verify` (read-only). Show the user the console lines and point them to
      `artifacts/prior_rounds/library_candidates/round_NN/proposal/round_NN.md` (parameter diff,
      confirmation results, replay accounting, review list), which you do not open.
   4. On the user's approval of an `adopt_candidate` or `keep_control` decision,
      `cp artifacts/prior_rounds/library_candidates/round_NN/proposal/round_NN.json
      benchmarks/prior_rounds/library/round_NN.json` and the same for `round_NN.md` (the
      rationale). For a `review_required` decision, or when the user wants review-list items, a
      new family, or a search-space change handled, run the prior designer:
      `PY -m oci.rounds barrier run --role prior-designer --round N` (in the background; the tree
      must hold round N−1's fold commit, which the clone starts from; the clone gets the
      decision and proposal). It prints the files of the designer's patch and its hash, then the
      report (files, library hash, tests, direction of the change);
      `PY -m oci.rounds barrier apply --round N` applies the patch to the working tree. A library
      other than the decision's winner is frozen only with an override the user decides: write
      `artifacts/prior_rounds/library_candidates/round_NN/override.json` as
      `{"schema": "oci_prior_optimizer_override_v1", "library_sha256": SHA, "reason": ...,
      "decided_by": ...}` with the SHA-256 `library check` prints. A search-space change is an
      `update_policy.json` change the user approves; then rerun `library optimize --round N
      --fresh`.

   Run `PY -m oci.rounds library check --round N` yourself (hash, DL quantiles, small-P
   fractions, and whether the library's profile is current). For N ≥ 2, also run
   `PY -m oci.rounds library profile --round N --against N-1` and show the user its console
   aggregates (shares, counts, hashes). Never open the profile files under
   `artifacts/prior_rounds/library_profiles/`: they hold program structures, which are designer
   material. The rationale (`round_NN.md`, the optimizer's proposal or the designer's) carries
   the before/after table and the decisions under `benchmarks/prior_rounds/update_policy.json`;
   the user reads it there.
2. **Commit and freeze (gate).** Show the user `git status --short` and `git diff --stat`; on
   approval commit the library (and any library code or preset) with the attribution trailer,
   then `PY -m oci.rounds library freeze --round N` (it requires a committed library, a clean
   tree, and, for N ≥ 2, round N−1 folded and the step-1 `library profile --round N --against
   N-1` still current and complete for the committed library: every layer, the round's own
   `SparseTabularCausalPFN_programs_roundNN` preset, the update policy's standard settings and current
   SHA-256, and a comparison that does not reject it; and, from the policy optimizer's
   `applies_from_round`, a `library optimize` decision that still verifies, does not require
   review, and whose winner is the committed library, or an `override.json` naming it; the
   ledger records `optimizer: decision` or `override`). For N ≥ 2, then
   `PY -m oci.rounds barrier clean --role prior-designer --round N` if the designer ran.
3. **Training (gate).** Prepare, never launch:
   - Round 1: `ROUND=01 STAGE=both ./scripts/train_programs_round.sh`.
   - Round N ≥ 2, warm start: `ROUND=NN STAGE=both
     TABULAR_INIT_FROM=artifacts/prior_rounds/round_{N-1}/SparseTabularCausalPFN_programs_round{N-1}
     MM_INIT_FROM=artifacts/prior_rounds/round_{N-1}/MultimodalTabularPFN_programs_round{N-1}
     ./scripts/train_programs_round.sh` (with the library path and init flags the script's
     header describes for rounds without a preset). Stage 3 then takes the round's new tabular
     head and the previous round's temporal encoder (`MM_INIT_HEAD=tabular_init_dir`, the
     default). Set the warm-start Stage-2 learning rate with the user when round 2 is set up.
     Use a from-scratch rebuild instead when `benchmarks/prior_rounds/program.json` schedules one
     for this round.
   Stage 3 reads 64-token note chunks (`multimodal_presence_chunks64_rich_2026-12-11`) and stops at
   once without the matching Stream-A cache, so include its build, before Stage 3 starts, in
   the commands: `NOTE_CHUNK_TOKENS=64 OUTPUT_DIR=artifacts/mmai_v23_multimodal_cache_chunks64
   ./scripts/prepare_mmai_v23_cache_h200.sh` (once per GPU host).
   The user runs it on the GPU host. Do not start GPU work on this machine.
4. **Challenger** (any time after the freeze; runs in parallel with training).
   `PY -m oci.rounds barrier run --role heldout-challenger --round N` (in the background).
   Relay its report (counts, hashes, tags, DL summary) to the user. Then
   `PY -m oci.rounds heldout remaining --round N`, `PY -m oci.rounds heldout close --round N`,
   and `PY -m oci.rounds barrier clean --role heldout-challenger --round N`.
5. **Generate.** `PY -m oci.rounds generate --round N --split val` and `... --split test`.
   Record-program draws reuse the rendered `validation` and `test_iid` corpora (no LLM cost once
   they are rendered); before rendering, run `--part tabular` and later `--part heldout`. Round
   N's heldout test draws are generated only after round N−1's sealed runs exist (adding draws
   rewrites the arm manifests an earlier pre-registration pinned).
6. **Register and validate** (after training finishes; the user tells you, or the run's final
   `checkpoint.pt` and log show the last step).
   `PY -m oci.rounds register --round N --tabular RUN_DIR --multimodal RUN_DIR` (refused for a
   checkpoint not trained on the frozen round library; tell the user, never work around it), then
   `PY -m oci.rounds evaluate --round N --split val` (until round N's raw-X settings exist it
   scores the raw-X suite with the interim `baseline_hparams_raw_x.json` and says so). Show the
   user the validation report. It
   is the visible tuning split: anything decided from it (baseline settings, method fixes) is
   recorded before step 7. Tune the baseline settings as `docs/prior_rounds.md`, "Baseline
   settings", gives (step 7 refuses settings that are not tuned): every round, the raw-X suite on
   this round's val split, `PY scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json
   --suites raw_x --round N --out artifacts/prior_rounds/baseline_tuning/raw_x_round_NN` on this
   machine; and, when `evaluate` notes them as not tuned (normally only round 1), the heldout
   suites (`--suites text_stream,explicit_multimodal`; GPU for the explicit features) as commands
   the user runs on the GPU host. Show the user each `report.md`;
   on approval, install each suite's two files as the run's closing `cp` lines print them:
   `baseline_hparams_selected_<suite>.json` as the settings file its rule names
   (`benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json` for raw-X, a new file every
   round), and `baseline_provenance_<suite>.json` as
   `benchmarks/prior_rounds/baseline_provenance/raw_x_round_NN.json` (raw-X, every round) or
   `benchmarks/prior_rounds/baseline_provenance/<suite>.json` (heldout suites, once); commit them
   (gate). Step 7 refuses a settings file without a matching provenance record (a stale raw-X
   record or file from another round, the interim raw-X file, another val manifest, changed
   designed draws, a changed grid, other baseline preprocessing, another featurizer, or a
   substituted file); identical winners of a fresh tuning are fine.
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
   `artifacts/prior_rounds/feedback/`. The designer's version labels the unsealed test section
   as the input to the update rule and the val section as visible validation, excluded from it,
   and adds exploratory paired differences per group (current model minus the comparator forest
   in CATE RMSE; from round 2, the G1 and G2 differences against the previous checkpoint) with
   program-level intervals, flagging groups with fewer than five independent programs. They are
   not endpoints. The challenger's version has neither the labels nor the paired differences,
   and neither version shows the reserve. The designer's command also writes the test section's
   paired differences as typed JSON (`round_NN_designer_feedback.json`, `oci_prior_feedback_v1`),
   the input of round N+1's `library optimize`.
10. **Fold (gate).** `PY -m oci.rounds fold --round N` copies the round's specs to
    `benchmarks/prior_rounds/burned/round_NN/`; commit the burned specs, feedback, and ledger
    on approval.
11. **Report.** `PY -m oci.rounds report --audience user` for the progress table. Round N+1
    starts at step 1.

Only when the user explicitly asks: `PY -m oci.rounds unseal --reserve --confirm-reserve-unseal`.

## Prompts and instructions

`barrier run` builds the prompts from the templates in `oci/rounds/barriers.py`
(`ROOM_PROMPTS`, `DESIGNER_PROMPT`; the designer's warm-start or from-scratch wording follows
`rebuild_every_rounds` in `program.json`) and appends the role instructions in
`benchmarks/prior_rounds/agents/ROLE.md` to Claude Code's system prompt. Change either only
with a test in `tests/test_rounds_barriers.py`, then rerun the self-test.

## Troubleshooting

- *A pool was authored under a faulty rule and nothing is scored yet.* Only with the user's
  approval: `PY -m oci.rounds heldout reset --round N --confirm-reset` (or `PY -m oci.rounds
  reserve reset --confirm-reset`), a deviation entry in
  `docs/design_notes/prior_rounds_protocol.md`, then a fresh role session (`barrier clean`
  first if its room remains). A reset is refused once the heldout part is generated or the
  round is scored, sealed, pre-registered, or folded.

- *A frozen library must be replaced and nothing of its round is submitted, trained, or
  scored.* Only with the user's approval: reset any pools first, then `PY -m oci.rounds library
  reset --round N --confirm-reset`, a deviation entry, commit the revised library, and `library
  freeze` again. Move run directories trained on the discarded library aside.

- *The self-test fails.* Report the failing rows. Check that `claude` and `bwrap` are on
  `PATH`, that the workspace is on local disk (bubblewrap creates mount points in the working
  directory, which fails intermittently on network mounts such as sshfs), and whether managed
  settings changed what Claude Code allows. Change the barrier code only with a test in
  `tests/test_rounds_barriers.py`.
- *`barrier run` refuses for the self-test.* The record is missing, failed, older than 24 hours,
  or for another Claude Code version or barrier code: rerun `barrier selftest`.
- *A barrier session reports a refused call it needed.* If the information is meant for that
  role, add it to `role_inputs` (or the designer's settings) in `oci/rounds/barriers.py` with a
  test, and rerun the self-test.
- *A barrier session stopped early.* Run the same `barrier run` again: the room or clone and the
  drafts are kept, and accepted programs are already sealed.
- *`heldout submit` refuses because the library is not frozen.* Finish round step 2 first.
- *Submission cap reached with targets unmet.* Tell the user; with their agreement close with
  what was accepted (`heldout close --round N --allow-short`). Do not raise the cap mid-round.
- *`seal-run` refuses because `heldout_bench/FREEZE.json` is missing or an arm's manifest
  lacks it.* The test arms were not generated against the freeze; follow "One-time: the
  held-out corpora". Never rerun the freeze once a test arm exists.
- *A report contains program contents.* Rule 4; tell the user.
