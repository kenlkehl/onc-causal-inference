# Prior rounds: iterative training priors with rolling held-out mechanisms

The causal foundation models (`SparseTabularCausalPFN` and the Stage-3 `MultimodalTabularPFN`)
approximate the posterior under their training prior, so the prior is the model. The prior
rounds develop that prior iteratively and test it honestly:

- **The prior** is a frozen *program library*: a hierarchical, simplicity-weighted grammar over
  causal data-generating programs, mixed with fixed programs and the legacy tabular families
  ([tabular PFN](tabular_pfn.md)).
  Short programs are likely and long ones possible, so breadth costs little on simple studies.
- **Each round** freezes a library, trains the models on it, and scores them on mechanisms that a
  separate challenger wrote *after* the freeze without seeing the library: a visible val split
  for tuning and a sealed test split that is unsealed once per round. The round's mechanisms are
  then folded into the material later libraries may use.
- **A reserve** of mechanisms, written once by another isolated author, is scored by every round's
  models and stays sealed until the user asks to unseal it, giving a progress curve that no round
  has trained on.

The procedure is the `prior-rounds` skill (`.claude/skills/prior-rounds/SKILL.md`); the
protocol, endpoints, and pre-registration format are in
[the protocol note](design_notes/prior_rounds_protocol.md); everything runs through
`python -m oci.rounds` (`oci/rounds/`).

## The program language

`causal_programs/` (a numpy-only package beside `oci/`, imported by `oci` and `heldout_bench`
and importing neither) describes a causal data-generating program as JSON (`causal_program_v1`):
covariates (or the columns of an external table), roles, typed expression trees for treatment,
outcome, and effect, a link, and calibrated targets (treatment rate, control risk, effect regime).
Programs are either `tabular` (they generate their own covariates; used for the tabular model,
down to one column) or `table` (they read documented columns of the held-out benchmark's
synthetic patients; used for both models on rendered clinical records). The grammar
(`causal_grammar_v1`) gives every program an exact description length (DL) in bits, which the
rounds use as their novelty measure.

```bash
python -m causal_programs catalog            # language reference (operators, covariates, roles)
python -m causal_programs validate FILE [--observed-columns a,b] [--plugins DIR]
python -m causal_programs dl FILE --grammar GRAMMAR.json
```

Operator plugins (`--plugins DIR`) add operators for held-out programs. A plugin file may import
only `numpy`, `math`, `causal_programs.expr`, and `causal_programs.schema`, and is checked before
import (`causal_programs.plugins.check_plugin_source`).

## A round

| Step | Command | Gate |
|---|---|---|
| 1. Design the library (round 1 ships with the framework; later rounds: the `prior-designer` subagent) | `python -m oci.rounds library check --round N` | |
| 2. Commit and freeze it | `python -m oci.rounds library freeze --round N` | commit |
| 3. Train the tabular model, then Stage 3 | `ROUND=NN STAGE=both ./scripts/train_programs_round.sh` (on the GPU host) | GPU |
| 4. The `heldout-challenger` subagent writes and submits programs; close the round | `heldout submit`, `heldout remaining`, `heldout close --round N` | |
| 5. Generate cohorts | `generate --round N --split val`, `--split test` | LLM (rendering, once) |
| 6. Register the checkpoints and score val | `register --round N --tabular RUN [--multimodal RUN]`, `evaluate --round N` | |
| 7. Pre-register, then seal the test split and the reserve | `prereg --round N`, `seal-run --round N --split test`, `--split reserve` | commit |
| 8. Unseal the round's test split | `unseal --round N` | |
| 9. Aggregate feedback | `report --audience designer`, `--audience challenger` | |
| 10. Fold the round's programs into `benchmarks/prior_rounds/burned/` | `fold --round N` | commit |
| 11. Progress table | `report --audience user` | |

The reserve is written once, after round 1's freeze (`reserve submit`, `reserve close`,
`reserve generate`), and unsealed only with `unseal --reserve --confirm-reserve-unseal`. Round
1 trains from scratch (45,000 tabular steps, then 1,500 Stage-3 steps); later rounds warm-start
both models from the previous round (`TABULAR_INIT_FROM`, `MM_INIT_FROM`; about 10,000 tabular
steps), with a from-scratch rebuild every `rebuild_every_rounds` rounds
(`benchmarks/prior_rounds/program.json`).

**Novelty.** A submitted program is scored under the frozen library's grammar: its full DL for
tabular programs, the DL of its mechanism (expressions, link, regime, targets, parameters; leaves
over its required columns) for table programs. It is accepted when that DL reaches the
`novelty.dl_quantile` percentile (95) of DLs of programs sampled from the grammar, or, for
tabular programs, when the grammar cannot express it. Duplicates of named, burned, round, or
reserve programs are rejected. An accepted program is moved into the sealed root at once; after
the round closes, a keyed hash splits the accepted programs into val (40%) and test (60%).

**Endpoints.** Per round on its test split (Holm-adjusted): each round-N model's pooled
heterogeneity skill against zero and against the comparator causal forest (`causal_forest_raw_x`
on tabular cohorts, `causal_forest_explicit` on rendered records), and the paired difference
between the round-N and round-(N−1) model of each family (skill and CATE RMSE), which measures
what round N's prior added on mechanisms new to both. Results are also broken down by tag, DL
bucket, feature-count bucket, and context size.

## Who sees what

| Role | Agent | Sees | Never sees |
|---|---|---|---|
| Orchestrator | the main Claude Code session running the skill | command output (counts, hashes, metrics) | library internals, program contents, the sealed root |
| Prior designer | `.claude/agents/prior-designer.md` | the library, prior code, burned programs, aggregate feedback | unburned held-out programs, challenger and reserve workspaces, test and reserve inputs, the sealed root |
| Held-out challenger | `.claude/agents/heldout-challenger.md` (fresh each round) | `causal_programs`, [the challenger guide](prior_rounds_challenger.md), `program.json`, burned programs, aggregate feedback | the library, the model and prior code, the reserve, the sealed root |
| Reserve author | `.claude/agents/reserve-author.md` (once) | `causal_programs`, the challenger guide, `program.json` | everything round-specific, the library, the sealed root |
| User | | everything visible; the reserve when they unseal it | |

Each subagent definition registers `.claude/hooks/barrier_guard.py ROLE` as a PreToolUse hook,
with rules in `.claude/hooks/barrier_policy.json`. The challenger and reserve author run in
allowlist mode: they read only their listed paths, write only their workspace
(`$OCI_ROUNDS_WORKSPACE/{challenger,reserve}/`, default `/tmp/oci_rounds`), and run only
`causal_programs`, their `oci.rounds` submit commands, and `ls`/`mkdir` in their workspace, with
no pipes, redirections, quoting, globbing, or variable expansion, and every path argument checked.
The prior designer runs in denylist mode. Every role refuses the sealed roots and any directory
under a `SEALED` marker. The skill spawns the challenger and reserve author with fixed prompt
templates, so nothing the orchestrator knows about the library reaches them, and it starts each
session with a barrier self-test.

## Setup on a machine

- Set `OCI_HELDOUT_ORACLE_ROOT` (the sealed root) in the git-ignored
  `.claude/settings.local.json` (`{"env": {"OCI_HELDOUT_ORACLE_ROOT": "..."}}`) and start Claude
  Code from the repository root, so subagents inherit it without naming it.
- Create the git-ignored `.claude/hooks/barrier_policy.local.json` with
  `{"sealed_roots": ["<the sealed root>"]}`.
- Render the `heldout_2026-12-09` corpora once with Claude Haiku
  ([held-out cohorts](pfn_evaluation.md#generating-held-out-cohorts)): `validation`, then
  `python -m heldout_bench.cli freeze` (commit `heldout_bench/FREEZE.json`), then `test_iid` and
  `test_shift`. Test arms are generated only against a matching freeze record, and every sealed
  run checks that each scored arm's manifest carries it, so the freeze is not rerun once a test
  arm exists. Table programs reuse the rendered corpora at no further LLM cost.
- Stage 3 needs the format-3 `mmai_v23` cache (`./scripts/prepare_mmai_v23_cache_h200.sh`).

## Running rounds with Claude Code

After the setup above, start Claude Code from the repository root (custom agents, skills, and
`settings.local.json` load only at session start) and ask for the step you want, for example
`/prior-rounds Start round 1` or `/prior-rounds Continue round 1: set up the reserve and run
the challenger`. Each session begins with the skill's preflight: the two local files and a
barrier self-test, in which a test challenger and a test reserve author try reads the hook must
refuse. The orchestrator stops for the user before every commit, GPU job, LLM spend, and reserve
unseal, and prints training commands for the GPU host instead of launching them. Run one
orchestrating session at a time: it writes the ledger, and the library freeze needs a clean tree.

On a new setup, round 1 runs in this order:

1. Preflight and barrier self-test.
2. `library check --round 1`, then `library freeze --round 1`.
3. In parallel:
   - round-1 training on the GPU host (45,000 tabular steps, about 66 hours on an H200, then
     Stage 3);
   - the reserve author, `reserve close`, and `reserve generate --part tabular`;
   - the challenger, `heldout close --round 1`, and `generate --round 1 --split val` and
     `--split test`, each with `--part tabular`;
   - rendering: a pilot and cost projection, then `validation`, the `heldout_bench` freeze, and
     the test arms.
4. After rendering: `reserve generate --part heldout`, and `generate --part heldout` for both
   splits.
5. After training: `register`, `evaluate`, `prereg`, `seal-run --split test` and
   `--split reserve`, `unseal --round 1`, the feedback reports, `fold`, and `report`.

## Limits

- Novelty is measured against the library's grammar and named programs, not against the legacy
  family samplers the library mixes in, so a held-out program close to a legacy family can be
  accepted.
- The hook stops accidental access between cooperating agents. It is not a sandbox: the
  barriers also rely on the agents' instructions and the orchestrator's rules.
- The raw-X baseline settings (`benchmarks/prior_rounds/baseline_hparams_raw_x.json`) are interim;
  they may change only on a round's val split, and each pre-registration hashes them.
- A cohort is scored only when each arm of its context has at least two patients and both outcome
  values (the cross-fitted baselines cannot fit other contexts). The rule reads context labels
  only and applies to every method alike; rare-outcome programs lose more small contexts.
- Table programs that the grammar cannot express are refused, and table novelty is computed after
  pruning `requires` to the columns the mechanism reads.
- Round N's heldout test draws are generated only after round N−1's sealed runs, because adding
  draws rewrites the arm manifests an earlier pre-registration pinned.

## Files

| Location | Contents |
|---|---|
| `benchmarks/prior_rounds/program.json` | Round settings (splits, targets, caps, novelty quantile, draws, context sizes, corpus pools, tag vocabulary) |
| `benchmarks/prior_rounds/library/round_NN.{json,md}` | Each round's library and its rationale |
| `benchmarks/prior_rounds/burned/round_NN/` | Folded programs and plugins |
| `benchmarks/prior_rounds/methods_round_NN.json` | Each round's methods file |
| `benchmarks/rounds_ledger.jsonl` | Append-only, float-free ledger |
| `docs/design_notes/prior_rounds/round_NN_preregistration.md` | Each round's pre-registration |
| `artifacts/prior_rounds/round_NN/`, `artifacts/prior_rounds/reserve/`, `artifacts/prior_rounds/feedback/` | Visible inputs and val results, sealed-split inputs (`SEALED`), aggregate feedback |
| `$OCI_HELDOUT_ORACLE_ROOT/prior_rounds/` | Sealed programs, oracles, and results |
