# Round 8 identification review

**No eligibility or truth defect found.** This post-lock review used the disclosed synthetic source and design, the challenge and analysis plan, the supplied truth audit and the Round 7 design note. I checked all six supplied hashes and reproduced the original audit output for 96 draws. I saw no estimator or prediction results and ran no fits.

## Population checks

Assignment, response and observation use separate innovations after the chart is rendered and its sufficient summaries recovered. This gives exchangeability for the entire recorded baseline by construction. It need not survive deletion of encounters. In `sugar_chart` the remaining chart distribution cancels from the two-state likelihood ratio. Forward enumeration of the four check opportunities and the lab and report branches verified both states have positive mass in all 270 patterns and recovered the marginal risks and variances.

I recomputed population references from 4,350 census rows, conditioning the Robinson score on each assignment to include variation in its conditional mean. For RMST I solved for an influence value at each observed time. Given each full failure time its mean must equal the centered restricted time. Given each censor time its mean must vanish. All 126 supported arm cells had unique solutions agreeing with the reference variances. The six treated cells with certain loss at day 84 had incompatible equations.

| Law | Unsupported mass | Compatible population ATE |
|---|---:|---:|
| winter_policy | 18.56% | [−0.20283, −0.01723] |
| home_transfer | 33.92% | [−27.20953, 33.75982] days |

The latter lower limit uses detection at day 126. Allowing events arbitrarily soon after loss gives an infimum of −37.96883 days. Even with support, the corresponding regions average only 4.18 treated patients in `winter_window` and 4.65 treated patients at risk on day 252 in `home_register`. For single-patient probability q of contributing to a cell, its expected count is 1,024q and its chance of being empty is (1 − q)¹⁰²⁴. The companion laws also change treated responses, so comparisons cannot isolate support.

## Interpretation limits

- **Capture.** The renal register preserves the summaries needed for transport. Having at least four visits with neither code system ever observed has probability 3.91 × 10⁻⁹ in context and 9.26% in queries. Among patients under 70 with systolic pressure below 140 and no routine notes or series, the mean contrast shifts from −1.77 to +0.48 when averaging over the hidden register.
- **Shortcuts.** Ordered word lengths distinguish all 25 first-sentence templates without note types. In all 16 tabular contexts, only three columns were complete. One other column uniquely matched the albumin range and precision. Together these were the four active columns. Each nuisance column has at least 7.5% missingness, giving a union bound of 212 × 0.925¹⁰²⁴ for any complete nuisance column per context. These are possible shortcuts. They do not reveal oracle fields or establish that any model used them.
- **Scope.** The Round 7 note also describes finite observed states, latent averaging and paired support challenges. The encounter ordering, within-visit pairing and billing reversal are distinct additions. The theoretical timing-deletion errors do not directly apply to a bag mode retaining timing summaries. Round 8 uses the reciprocal of Round 7’s κ while preserving the ESS convention, changes binary and RMST scales, and includes additional score variance.

Run [the supplemental check](review_identification.py) with `python -B` from the source root, using its relative path and a single CPU thread. Compare with [recorded output](review_identification.txt).
