# Text-recovery experiment

`scripts/run_text_recovery.py` measures how much causal information a method
recovers when patient characteristics appear only in clinical text. It uses a
data generating process with a known, constant risk difference, so an error can
be traced to concept discovery, value extraction, representation learning, or
effect estimation. It does not use Stage 1, the handoff, modifier tests, or
DINA.

## Data generating process

`synthetic_data/probability_dgp.py` samples five independent uniform binary
variables: ECOG 2 or 0 (`C1`), creatinine clearance 40 or 90 mL/min (`C2`),
squamous or adenocarcinoma histology (`M`), handedness (`D1`), and living
arrangement (`D2`). Then

- `e = sigmoid(log 3 * (C1 + C2))`, which is 0.1, 0.5, or 0.9;
- `p0 = 0.30 + 0.10 C1 + 0.10 C2` and `p1 = p0 + 0.20 + gamma M`.

With `--gamma 0` (the default) every patient's risk difference is 0.20, the
population ATE is 0.20, and the unadjusted difference is 0.36. The main
generator's logistic equations cannot express this. The treatment and outcome
uniforms are stored, so cohorts with another `--gamma` share covariates,
treatments, and outcome draws.

## Text conditions

A condition is `T1_<tokens>` or `T2_<tokens>`, for example `T2_512`; lengths are
Qwen3-1.7B tokens, within 5%.

- **T1** states the five values as labeled fields, in random order.
- **T2** is clinical prose that Qwen3-8B writes from the five facts
  (`FAITHFUL_PROSE_PROMPT`). A rule-based validator requires each fact exactly
  once with its value and rejects added measurements, diagnoses, drugs, and
  interpretations of a value; a failed draft is rewritten. A patient whose
  drafts all fail gets plain sentences of the same facts, flagged `fallback`.
  One prose core per patient is reused at every length.

Administrative filler, drawn independently of the values, treatment, and
outcome, fills each document to its length at random positions. Nothing is
truncated.

## Methods

| Output name | Method |
|---|---|
| `qwen_frozen` | Frozen Qwen3-1.7B, last nonpadding token's last-layer state |
| `qwen_lora` | The same representation with LoRA adapters trained jointly with the heads |
| `explicit_discovered` | Discovered catalog, extracted values |
| `explicit_discovered_winsorized` | Sensitivity analysis: the same values, with numbers clipped to their 1st and 99th training percentiles |
| `explicit_supplied` | Diagnostic: the five true concepts are supplied, values are extracted |
| `oracle/true_values` | Diagnostic: true values |
| `oracle/true_nuisances` | Diagnostic: true propensity and outcome probabilities |
| `oracle/unadjusted` | Difference in outcome proportions |

All fitted methods use the same three MLP heads (propensity, control outcome,
treated outcome), loss, folds, internal validation rows, and early stopping.
The ATE is the mean of `dr_scores` with propensities clipped to [0.02, 0.98].

One fifth of the patients are reserved for the catalog; the rest are
cross-fitted in five folds. The catalog uses Stage 2's discovery, definition,
merging, and unmapped-concept prompts and validators on the reserved patients'
notes, without treatments, outcomes, or the true variables. It is a reduced
version of Stage 2:

- Merge batches hold 8 variables, with at most 8 rounds and 1 repair per batch.
- Merge groups are validated one at a time, so an invalid group does not
  discard a reply's valid groups.
- A variable is kept only when at least 5% of 200 reserved patients have a value
  for it and those values differ.
- Stage 2's aggregate review and definition refinement, extraction-failure
  filter, and post-extraction merging do not run, so a faulty definition or
  merge is not corrected.

Merging orders variables with the Qwen3-Embedding-0.6B embedding model.
Extraction uses Stage 2's prompt and keeps observed, not documented,
documented unknown, and failed cells apart.

`screen.json` lists candidate confounders: concepts whose removal raises both
the treatment and the outcome loss in at least 80% of the outer training sets,
by more than two standard errors on average. The training sets overlap, so this
is a stability rule, not a test. Near recodings of a concept (Cramér's V of at
least 0.9 between extracted answers) are removed together with it.

The `probe` stage is a diagnostic that reads the truth. It fits a linear probe
for each true value on the frozen states, which shows how well the states hold
that value, and a ridge logistic regression of treatment on the same states,
which shows how much of the frozen method's error comes from its MLP heads.

## Running it

Qwen3-8B must be served by an OpenAI-compatible server (`--llm-url`). The
direct methods need a GPU and `peft`, which is not in OCI's locked
dependencies.

```bash
python scripts/run_text_recovery.py cohort,texts,benchmarks,evaluate --out OUT --conditions T1_128
python scripts/run_text_recovery.py prose,texts,audit --out OUT --conditions T2_128
python scripts/run_text_recovery.py catalog,extract,explicit,winsorized --out OUT --conditions T1_128,T2_128
python scripts/run_text_recovery.py frozen,lora --out OUT --conditions T1_128,T2_128 --device cuda:0
python scripts/run_text_recovery.py probe,evaluate --out OUT --conditions T1_128,T2_128
```

`--n` (default 5000) and `--seeds` (default `101,202,303,404,505`) set the
cohorts. Finished outputs are skipped on a rerun, LoRA resumes by fold, and
different settings in the same `OUT` are refused.

## Outputs

- `seed_*/observed.parquet`, `seed_*/texts/`: what the methods read.
- `seed_*/<condition>/`: `catalog.json` (candidates, merges, evidence packets,
  eligibility), extractions, `screen.json`, LoRA checkpoints, and
  `predictions/*.parquet` with out-of-fold nuisances and AIPW scores.
- `oracle/`: the truth, prose cores, fidelity audits, probes, and diagnostic
  predictions. No method reads it.
- `evaluation/`: `frozen_hashes.json` (written before the truth is read),
  `estimates.csv`, `summary.csv`, `catalogs.json`, and
  `supplied_extraction.json`.

A generating variable counts as recovered when a catalog variable denotes it (by
name, description, or the candidates merged into it) and its extracted values
match the truth for at least 90% of estimation patients,
using a value map learned on the reserved patients. Five seeds are exploratory:
`covered_seeds` is a count, not an estimate of coverage.
