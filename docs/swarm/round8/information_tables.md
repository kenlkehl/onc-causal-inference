# Population calculations after disclosure

See [assumptions and interpretation](information.md). These are exact census calculations rounded for display. No estimator was run.

## Identifiable populations

| Law | Information granted | CATE RMSE floor | Floor / randomized outcome SD | ATE bias, complete outcomes | ATE bias, observed risk sets |
|---|---|---:|---:|---:|---:|
| winter_window | No encounters | 0.00000 | 0.00000 | -0.09360 | — |
| winter_window | Plus total flares | 0.00000 | 0.00000 | -0.04041 | — |
| home_register | No encounters | 0.00000 | 0.00000 | -6.36884 | -2.52078 |
| daily_function | No encounters | 0.00000 | 0.00000 | 0.00000 | — |
| knee_course | No encounters | 4.92976 | 0.68290 | -0.88888 | — |
| knee_course | Plus absolute sign | 4.92976 | 0.68290 | -0.88888 | — |
| sugar_chart | No encounters | 0.18181 | 0.36370 | -0.00361 | — |
| sugar_chart | Plus check count | 0.11120 | 0.22245 | 0.00009 | — |
| clinic_link | Visit count, no delays | 1.02190 | 0.17467 | -0.11483 | — |
| balance_training | No encounters | 100.01026 | 0.72368 | 3.12993 | 2.70215 |
| balance_training | Plus absolute sign | 100.01011 | 0.72368 | 3.12993 | 2.75927 |
| knee_margin | No encounters | 0.43732 | 0.05365 | -1.50254 | — |
| knee_margin | Plus absolute sign | 0.43732 | 0.05365 | -1.50254 | — |

## Missing support

| Law | Information granted | Minimum error probability |
|---|---|---:|
| winter_policy | No encounters | 0.18560 |
| winter_policy | Plus total flares | 0.14830 |
| home_transfer | No encounters | 0.21079 |

## Extra information from observed settings

Giving an oracle the setting counts by procedure and the latest procedure's setting availability leaves 0.879974 of the conditional sign variance, averaged over the nonzero signs.

- knee_course has a bag RMSE lower bound of 4.62446.
- knee_margin has a bag RMSE lower bound of 0.41023.

## Clinic link after hiding the entire encounter feed

| Population function | CATE RMSE in queries | Mean over queries minus ATE |
|---|---:|---:|
| Conditional effect in queries | 2.21534 | 0.00000 |
| Conditional effect in context | 5.17455 | -0.88177 |
| Conditional effect ignoring background | 2.88461 | 0.00000 |
| Contrast of observed arm means in queries | 2.24610 | 0.33296 |
| Contrast of observed arm means in context | 5.15304 | -0.61293 |

## Same raw features for two different histories

| Change | Law | Summaries | True effects | Presence equal | Bag equal | Sequence equal |
|---|---|---|---|---|---|---|
| Pairing | balance_training | 1, -1 | 118.32065, -118.91281 | yes | yes | yes |
| Order | knee_course | 1, -1 | 6.85000, -5.55000 | yes | yes | no |
| Order with setting missing | knee_course | 1, -1 | 6.85000, -5.55000 | yes | no | no |
| Delivery delay | clinic_link | 0, 1 | -5.11667, -8.41667 | yes | yes | yes |
