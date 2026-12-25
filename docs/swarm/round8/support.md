# Support errors in the two paired challenges

This post-scoring inspection uses [committed predictions](evidence) and the [disclosed design](design.md). It does not alter the promotion criteria. The two members of each pair also differ in treated response. They do not isolate a causal effect of reducing support.

## A true treatment gap can look like ordinary overlap

The target group has two or more exacerbation visits in the prior 90 days. Assignment is rare in winter_window and impossible in winter_policy. Mean and minimum are predicted treatment probabilities among those query patients. Flags are localized treatment warnings in that group. Clipped counts low clipped propensities across the 8,192 context rows per law. Empty counts studies with any recorded empty treatment cell or tail. These cells need not describe the target group. Held counts withdrawals out of eight.

| Study | Mode | Patients | True | Mean | Minimum | Flags | Clipped | Empty | Held |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| winter_window | off | 396 | 0.022 | 0.359 | 0.162 | 0 | 0 | 0 | 0 |
| winter_window | presence | 396 | 0.022 | 0.314 | 0.126 | 0 | 0 | 0 | 0 |
| winter_window | bag | 396 | 0.022 | 0.230 | 0.080 | 0 | 0 | 1 | 0 |
| winter_window | sequence | 396 | 0.022 | 0.198 | 0.054 | 0 | 0 | 1 | 0 |
| winter_policy | off | 379 | 0.000 | 0.343 | 0.125 | 0 | 0 | 0 | 0 |
| winter_policy | presence | 379 | 0.000 | 0.293 | 0.095 | 0 | 0 | 0 | 0 |
| winter_policy | bag | 379 | 0.000 | 0.205 | 0.051 | 0 | 0 | 3 | 0 |
| winter_policy | sequence | 379 | 0.000 | 0.173 | 0.034 | 0 | 2 | 3 | 0 |

An empirical empty cell can be small or happen by chance. The [default gate](../../../oci/swarm_pipeline/unified_v3.py#L15260) uses overlap, clipped tails and a finite screen for sufficiently large unsupported strata. This trial kept optional joint support features off. The default did assess treatment support in these studies.

### A concrete collision in winter_policy

Take an adult under 70 with missing dyspnea score, four office visits and procedure 99213 at each. The first and last visits have M54.50 on days −130 and −10. One exacerbation coded J44.1 occurs on day −45. Move the other J44.1 from day −100 to −80. All diagnoses and procedures are available on their service dates. Keep all other observations fixed.

Moving this one encounter changes the assignment probability from 0.49 to 0.00 but leaves **all raw encounter features identical** even if every available term survives selection. The count, latest age of each term, mean positions, last gap, span, recent fraction and persistence are unchanged. No downstream learner using only this map and the other unchanged channels can distinguish these two patients. This is a counterexample to exact recovery of the rule. It does not measure the frequency or explain all the misses.

## Limited and absent follow-up can both trigger withholding

For each group of eight, count studies with each trigger among withdrawn estimates. Triggers can coincide. Exhaustion denotes an empty late risk set, concentration denotes an arm-relative loss signal, and wall denotes an administrative censoring signal. The next two columns count follow-up flags among all query patients, separated by disposition. Width is the mean width in days of returned identification bounds on withdrawals. Early withdrawal can precede assessment of treatment support.

| Study | Mode | Held | Exhaustion | Concentration | Wall | Flags on held | Flags on returned | Width |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| home_register | off | 0 | 0 | 0 | 0 | 0 | 0 | — |
| home_register | presence | 0 | 0 | 0 | 0 | 0 | 0 | — |
| home_register | bag | 4 | 3 | 3 | 0 | 281 | 12 | 455.86 |
| home_register | sequence | 4 | 3 | 3 | 0 | 281 | 12 | 455.86 |
| home_transfer | off | 1 | 1 | 0 | 0 | 21 | 0 | 459.48 |
| home_transfer | presence | 1 | 1 | 0 | 0 | 21 | 0 | 459.48 |
| home_transfer | bag | 8 | 4 | 6 | 2 | 613 | 0 | 460.22 |
| home_transfer | sequence | 8 | 4 | 6 | 2 | 613 | 0 | 460.22 |

In home_register all patients have positive conditional follow-up. Every follow-up flag there is a false warning under the design. In home_transfer the gap affects only some query patients. See [the localization table](diagnostics.md#partial-identification) for counts and [the identification review](review_identification.md) for the expected sizes of the late risk sets.
