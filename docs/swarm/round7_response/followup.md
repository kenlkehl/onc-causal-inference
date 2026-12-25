# Optional follow-up screening after trial retirement

**The revised screen has only been checked on public synthetic examples.** It remains off by default. It changes which studies may receive a point estimate when enabled. The earlier experiment cannot validate this revision.

## What changed

In a 600-person example, all 100 treated patients in the middle of three equally common categories withdrew at half the horizon. The original linear learner missed the loss. Relabeling that category to the largest number triggered withholding. The same reversal occurred with continuous withdrawal times between .53 and .57. The revised learner found the affected group in all four cases.

Each training fold now encodes repeated numeric columns with two to eight finite levels as categorical. Two levels use one contrast. Missingness observed in training has a separate indicator. For unfamiliar query levels, the screen varies the unknown predictors’ contribution over the training range. As with missing text, this is a sensitivity calculation. Columns with more levels retain a linear effect.

Only the strongest qualifying proposal per arm can contribute warnings. If its interior fails corroboration, potential query matches appear in `query_advisory` alone. With a corroborated group, `query_localized` marks matches throughout the sensitivity range and `query_ambiguous` marks possible matches only. Both contribute to the existing V3.5 warning mask. The public survivor test now requires two advisories and zero warnings.

## Timing evidence

Untied withdrawals retain the continuous shape-four reference. Any repeated withdrawal time within 10⁻¹² of the normalized horizon scale switches both arms to a visit comparison. At each landmark, compare withdrawals in the preceding two grid steps (1/16 of the horizon) with patients observed beyond the landmark. Exclude earlier withdrawals and deaths through the landmark. Require at least 12 new group losses and estimated population impact of at least .015 of the horizon from those losses.

Within each held-out fold, the one-sided hypergeometric tail assumes exchangeable loss labels among eligible patients in the same arm, conditional on their total. Multiply by the number of possible score cutoffs at or above .5. For K folds take the r-th smallest adjusted tail, with r a strict majority, and multiply by K/r. Markov’s inequality on the number of small tails permits overlapping training sets. Apply the existing 62 arm-landmark correction. The recorded `timing_test` distinguishes the two references. Neither establishes a structural absence of follow-up. Coarsening can escape tie detection, ordinary risk differences can violate exchangeability, and small or diffuse losses can be missed.

## Public checks

When both remaining risk sets lost 90% at the same visit (36/40 and 360/400), the prior continuous formula gave an adjusted 9.08 × 10⁻⁵ in the first group. The visit comparison gave 1.0. The revised screen issued no warning.

The two follow-up test files passed 29 checks. Separately, we ran the public `test_followup_support._control` fixtures with seeds 0–5, first as supplied and then rounding only pre-horizon withdrawal times down to multiples of 1/32. These paired examples provide limited regression evidence.

| Control | Hits as supplied | Hits after rounding |
|---|---:|---:|
| Smooth, mixture, mortality, 25% retained spike | 0/24 | 0/24 |
| 5% retained spike | 0/6 | 0/6 |
| Abrupt cutoff | 6/6 | 5/6 |

The 5% retained spike generated advisory matches in 11 of 12 runs. One rounded abrupt cutoff (seed 0) remained advisory because the fitted interior contained one resolved outcome.
