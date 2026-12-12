# Round-1 program library (`round_01.json`)

`round_01.json` is the frozen training prior of prior round 1
(`prior_library_v1`, name `programs_round01`). The preset
`SparseTabularCausalPFN_programs_round01` trains on it through
`PriorConfig.library_path`. Its hash is the SHA-256 of the file's bytes.
`train_args.json` and every checkpoint record that hash, and a resumed run
refuses the file if its bytes have changed.

## Top-level mixture

`causal_programs.sample` makes each training study's first draw. It picks one
of three kinds of branch in proportion to their weights:

| Branch | Weight | What it produces |
|---|---|---|
| Grammar programs | 0.40 | A program from the simplicity-weighted grammar (regimes below), simulated by `causal_programs.simulate` at its own size and then padded |
| Legacy macros `legacy:<family>` | 0.50 in total | One of the eight legacy family samplers, run with the run's `PriorConfig` (the `SparseTabularCausalPFN_2026-12-09` prior, including `presence_modality_blocks`) |
| Named small-P programs | 0.10 in total | Fixed programs at P = 1 to 6, simulated and then padded |

The 0.50 for the legacy macros is split in proportion to the
`SparseTabularCausalPFN_2026-12-09` family weights:

| Macro | Weight |
|---|---|
| `sparse_oci` | 0.07 |
| `reequation_calc` | 0.04 |
| `nemotron_design` | 0.07 |
| `tree_subgroup` | 0.07 |
| `causal_scm` | 0.06 |
| `interacting_clinical` | 0.06 |
| `universal_nonparametric` | 0.06 |
| `informative_presence_ehr` | 0.07 |

As in the legacy prior, each legacy study draws its own P, log-uniform over
20 to 3,500 columns. Half of all training studies therefore keep the
large-P, high-noise regime the 2026-12-09 recipe was built for. The
grammar and named branches add the small-P regime and a hierarchy of
mechanisms that a single description length can score.

Why the mixture looks like this:

- A study costs about log2(1 / branch weight) bits at the top level.
- Simple mechanisms therefore stay frequent even as the library grows.
- Adding a family dilutes the existing ones only by that top-level cost, not
  in proportion to how many families there are.

## Named small-P programs

Each named program has one fixed mechanism, and every simulation draws new
data from it. Under the `benefit` regime, the treatment lowers the risk of
the adverse outcome.

| Macro | Weight | P | Mechanism |
|---|---|---|---|
| `one_confounder` | 0.02 | 1 | A single Gaussian confounder; homogeneous benefit (logit) |
| `one_confounder_one_modifier` | 0.02 | 2 | An ordinal (ECOG-like) confounder, with a hinge in the propensity, and a binary modifier; benefit larger where the modifier is present |
| `two_confounders_two_modifiers` | 0.015 | 4 | Gaussian and binary confounders; log-normal and binary modifiers; crossover effect |
| `three_confounders_three_modifiers` | 0.01 | 6 | Gaussian, count, and binary confounders; Gaussian (read through a step), binary, and ordinal modifiers; risk-difference link |
| `single_binary_confounder` | 0.015 | 1 | A single binary confounder; homogeneous benefit |
| `single_mnar_confounder` | 0.01 | 1 | A log-normal confounder with self-dependent (MNAR) missingness; treatment and outcome read both its value and its `missing` indicator |
| `one_dual` | 0.01 | 1 | One Gaussian column that confounds and modifies the effect |

The named programs carry the smallest designs (P = 1 or 2) with certainty.
The grammar cannot guarantee them, because it spreads its mass over the
whole support.

## Grammar

The grammar starts from `causal_programs/examples/default_grammar.json`:

- all base operators;
- the same column-type, missingness, link, effect-regime, target, and
  expression hyperparameters.

It is a mixture of three complexity regimes. Each regime's role counts are
beta-geometric draws, truncated at the maximum shown.

| Regime | Weight | Expression depth (max) | Leaf prior | Active columns (max per role) | Declared noise columns |
|---|---|---|---|---|---|
| `simple` | 0.425 | 1 | Beta(9, 1), mostly bare columns | confounder 4, dual 2, modifier 3, prognostic 3, instrument 2 | up to 6, Beta-geometric(0.5, 8) |
| `medium` | 0.325 | 2 | Beta(3, 2.25) | confounder 10, dual 4, modifier 6, prognostic 8, instrument 3 | up to 12, Beta-geometric(1.5, 3) |
| `complex` | 0.25 | 3 | Beta(2.25, 3.5) | confounder 30, dual 8, modifier 15, prognostic 20, instrument 6 | up to 120, Beta-geometric(1.2, 6); more missingness (MCAR, MAR, MNAR) |

Role-count parameters (beta-geometric `(a, b)`; a smaller `a` or a larger
`b` gives more columns):

| Regime | Confounder | Dual | Modifier | Prognostic | Instrument |
|---|---|---|---|---|---|
| `simple` | (2, 3) | (5, 1) | (2, 1.5) | (2, 1.5) | (6, 1) |
| `medium` | (1.75, 3.5) | (2.5, 1.5) | (1.75, 3) | (1.75, 3) | (4, 1) |
| `complex` | (1.5, 5.5) | (2, 2.5) | (1.5, 5) | (1.5, 5) | (2, 2) |

The medium and complex regimes raise three operator weights above the base
grammar's: `wsum` 2.4 (base 0.8), `mul` 0.85 (base 0.5), and `if` 0.45
(base 0.3). A weighted sum reads several columns in one node, so these
regimes produce more equations with several inputs, and more products and
branches. The simple regime keeps the base weights.

A node is a leaf with probability equal to the leaf prior's mean: 0.9 in
the simple regime, 0.57 in the medium regime, and 0.39 in the complex
regime. The medium and complex regimes reach depth 2 and 3: interactions,
thresholds, conjunctions, and `if` branches.

The simple regime's role counts and its noise columns put its median
program at about 6 columns. Program sizes, before padding (4,000 draws per
regime):

| Regime | Share with P ≤ 5 | Share with P ≤ 10 | Median P |
|---|---|---|---|
| `simple` | about 0.49 | about 0.91 | 6 |
| `medium` | about 0.29 | about 0.66 | 8 |
| `complex` | about 0.04 | about 0.15 | 22 |

## How the grammar settings were chosen

The regime weights, leaf priors, operator weights, and role counts of the
medium and complex regimes were chosen with the update policy's
first-comparison procedure (`benchmarks/prior_rounds/update_policy.json`,
`library profile`). The starting point had regime weights 0.5/0.3/0.2, leaf
priors Beta(4, 1.5) and Beta(2.5, 2), base operator weights, and role
counts confounder (2, 3), dual (3, 1), modifier and prognostic (2, 2) in
the medium regime and confounder (1.5, 4), dual (2, 2), modifier and
prognostic (1.5, 3) in the complex regime. Its grammar draws were mostly
one-variable studies: 39% read exactly one input, 5% read four or more,
3% had an effect equation with two or more inputs, and 47% of intended
crossovers had no realized effect.

Five candidates were profiled under the round's training preset, on the
policy's exploration seeds and then its three confirmation seed sets:

- `unchanged`;
- `A`: leaf priors Beta(2, 3) (medium) and Beta(2, 5) (complex), and
  operator weights `wsum` 4, `mul` 1.2, `if` 0.6 in both;
- `B`: A plus regime weights 0.35/0.35/0.30 and role counts confounder,
  modifier, and prognostic (1.5, 4) and dual (2, 2) in the medium regime,
  (1.5, 7) and (2, 3) in the complex regime;
- `intermediate`: every changed parameter halfway between the starting
  point and B (this library);
- `role_only`: B's regime weights and role counts without A's expression
  settings.

On the exploration seeds B met every target band but failed the cost
guardrail: its programs had 2.27 times the starting point's mean
expression nodes, against a cap of 2, so the update rule rejected it.
Of the other candidates, the intermediate setting had the smallest summed
distance outside the target bands on the exploration seeds and on each
confirmation set (2.88, 2.59, and 2.39 scaled units, against 3.78 to 4.08
for A and 4.17 to 4.65 for `role_only`), passed every guardrail on all
four seed sets, and moved each target's functional counterpart toward its
band.

Grammar draws (5,000 per seed set, 928 rows) and whole-library P (2,000
studies, 48 rows), in percent. Each cell gives the starting point, then
this library: the exploration seeds first, then the range over the three
confirmation sets.

| Measure | Target | Exploration | Confirmation sets |
|---|---|---|---|
| Reads four or more inputs | 20 to 35 | 5.0 → 16.0 | 4.9–5.4 → 14.7–15.5 |
| Effect equation reads two or more inputs | at least 10 | 2.6 → 8.1 | 2.7–2.9 → 7.5–8.2 |
| No realized effect among intended crossovers | at most 35 | 47.4 → 43.6 | 44.8–49.2 → 38.5–41.4 |
| Reads exactly one input | at least 15 | 38.9 → 31.6 | 39.1–39.6 → 31.0–32.6 |
| Whole library, P ≤ 5 | 10 to 20 | 17.0 → 15.5 | 15.7–17.3 → 14.0–15.6 |
| Whole library, P ≤ 10 | 23 to 37 | 28.6 → 26.2 | 27.1–28.8 → 24.9–25.6 |
| Four or more functionally effective inputs (500 draws) | counterpart | 3.6 → 10.6 | 2.8–5.0 → 10.6–13.2 |
| Mean expression nodes | at most 2× | 4.4 → 6.9 | 4.5–4.6 → 6.7–6.8 |

The intermediate setting leaves three targets short of their bands. The
guardrails held: intentional null mass (25.4% → 25.8%), the simple regime's
one-input share (49.4% → 49.2%), rows with propensity outside [0.05, 0.95]
(6.6% → 6.8%), studies with a functional treatment input (69% → 70%) or
effect input (40.6% → 40.8%), and Stream B binding (100%). The profiles and the
comparison are private artifacts under
`artifacts/prior_rounds/library_candidates/round_01/`.

An effect input counts as functional when changing it moves the effect
equation's score and, through that score alone, the risk difference. Counting
any change in the risk difference instead, which a baseline-risk input also
produces through the link's curvature, gives 54% → 55%. Studies with two or
more functional effect inputs, the counterpart of the "effect equation reads
two or more inputs" target, go from 1.8% to 6.2% (500 exploration draws). The
exploration comparison under this definition (2026-12-12) has the same
guardrail outcomes, summed distances, and ranking as above.

## Padding

Grammar and named studies get extra noise columns. All of them have role 0:
the mechanism never reads them.

- **No padding** for 65% of these studies (`none_prob = 0.65`).
- **Otherwise,** a log-uniform number of extra columns, from 1 up to the
  3,500-column maximum, minus the program's own columns.
- **Column types.** Half of the padded studies use the legacy prior's mixed
  clinical types, with factor-correlated latent normals. The other half use
  the grammar's own column types and parameter grids. Neither type family
  therefore marks a column as noise.
- **Proxies.** In a quarter of the legacy-type padded studies, up to 24 of
  the extra columns are noisy proxies of program columns (correlation 0.55
  to 0.94).
- **Missingness.** Half of the padded studies give missingness to half of
  their extra columns, at rates of 2% to 60%. It is MNAR (depending on the
  column's own value) for 30% of those columns and MCAR otherwise.

With `num_features` set, as in the training monitor or the Stage-3 replay,
studies are padded to exactly that P. A program that already has more
columns keeps all of them.

`none_prob` is 0.65 rather than 0.45 because of the legacy macros:

- They are half the library and always have P ≥ 20.
- The share of whole-library studies with P ≤ 10 is therefore at most about
  0.5 × (none_prob + (1 − none_prob) × 0.25).
- At 0.45 that ceiling falls below the lower edge of the P ≤ 10 target band.

## Small-P calibration

| Measure | Target | Measured |
|---|---|---|
| Whole-library share with P ≤ 5 | 0.15 ± 0.05 | 0.155 |
| Whole-library share with P ≤ 10 | 0.30 ± 0.07 | 0.262 |

The measured values come from `library_small_p_fractions` over 2,000 studies
on seeds 0 to 1,999. In that sample:

- The branch shares were 0.40 grammar, 0.49 legacy, and 0.11 named.
- The median P was 57.
- The 90th percentile of P was about 1,410.

`tests/test_program_prior.py` checks the two targets.

## Stream B

`stream_b.library_prob = 0.5`: half of the multimodal Stream-B
informative-presence episodes take their mechanism from this library, via
`oci.tabular_pfn.program_prior.sample_library_program`. That function
returns a grammar or named program, never a legacy macro.
