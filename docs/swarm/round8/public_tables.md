# Development tables

The [public ledger](development.md) gives methods, targets and interpretation. All results concern synthetic examples exposed to development.

## Added noise

Each row summarizes five paired draws. ATE error here uses the query average. The last column gives all ratios in seed order. The protocol requires every draw to pass.

| Fit | Passed | Clean PEHE | Noisy PEHE | Clean ATE error | Noisy ATE error | PEHE ratios |
|---|---:|---:|---:|---:|---:|---|
| wide1 | 0 | 0.3131 | 0.5039 | 0.0760 | 0.0692 | 1.370, 1.756, 1.323, 1.787, 1.899 |
| wide2 | 1 | 0.3131 | 0.4543 | 0.0760 | 0.0888 | 1.130, 1.546, 1.336, 1.806, 1.417 |
| wide3 | 1 | 0.3131 | 0.4638 | 0.0760 | 0.0736 | 1.162, 1.498, 1.268, 1.655, 1.899 |
| off | 0 | 0.3131 | 0.4962 | 0.0760 | 0.1012 | 1.480, 1.805, 1.335, 1.601, 1.775 |
| presence | 0 | 0.3131 | 0.4962 | 0.0760 | 0.1012 | 1.480, 1.805, 1.335, 1.601, 1.775 |
| bag | 0 | 0.3131 | 0.4962 | 0.0760 | 0.1012 | 1.480, 1.805, 1.335, 1.601, 1.775 |
| sequence | 0 | 0.3131 | 0.4962 | 0.0760 | 0.1012 | 1.480, 1.805, 1.335, 1.601, 1.775 |
| wide | 1 | 0.3131 | 0.4638 | 0.0760 | 0.0736 | 1.162, 1.498, 1.268, 1.655, 1.899 |

## Other public checks

- Safeguards passed in 242 cases out of 242.
- off passed 8 of the eight remaining checks.
- presence passed 8 of the eight remaining checks.
- bag passed 8 of the eight remaining checks.
- sequence passed 8 of the eight remaining checks.
- wide passed 8 of the eight remaining checks.

## Public encounter contrasts

Means over three draws. Counts of hits and warnings sum over draws. Errors for deletion use the observable target. Stress uses the full target.

| Example | Mode | ATE error | PEHE | Arm RMSE | Propensity RMSE | Stress PEHE | Hits | Warnings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recording | off | 1.2072 | 1.2072 | 1.4511 | 0.2334 | – | 0 | 0 |
| recording | presence | 0.0945 | 0.0945 | 0.1024 | 0.0397 | – | 3 | 0 |
| recording | bag | 0.0945 | 0.0945 | 0.1024 | 0.0397 | – | 3 | 0 |
| recording | sequence | 0.0945 | 0.0945 | 0.1024 | 0.0397 | – | 3 | 0 |
| identities | off | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| identities | presence | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| identities | bag | 0.0829 | 0.2126 | 0.1487 | 0.0359 | – | 3 | 0 |
| identities | sequence | 0.0829 | 0.2126 | 0.1487 | 0.0359 | – | 3 | 0 |
| order | off | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| order | presence | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| order | bag | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| order | sequence | 0.0795 | 0.2006 | 0.1417 | 0.0377 | – | 3 | 0 |
| persistence | off | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| persistence | presence | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| persistence | bag | 1.1766 | 1.4794 | 1.5274 | 0.2334 | – | 0 | 0 |
| persistence | sequence | 0.0830 | 0.2044 | 0.1509 | 0.0401 | – | 3 | 0 |
| mixed | off | 1.2111 | 1.5088 | 1.5548 | 0.2349 | – | 0 | 0 |
| mixed | presence | 1.2334 | 1.5278 | 1.5599 | 0.2353 | – | 0 | 0 |
| mixed | bag | 1.2121 | 1.5097 | 1.5479 | 0.2345 | – | 0 | 0 |
| mixed | sequence | 0.0935 | 0.2708 | 0.2316 | 0.0650 | – | 3 | 0 |
| irrelevant | off | 0.1360 | 0.2946 | 0.1883 | 0.0458 | – | 3 | 0 |
| irrelevant | presence | 0.1360 | 0.2946 | 0.1883 | 0.0458 | – | 3 | 0 |
| irrelevant | bag | 0.1366 | 0.2640 | 0.1799 | 0.0518 | – | 3 | 0 |
| irrelevant | sequence | 0.1324 | 0.2840 | 0.1826 | 0.0495 | – | 3 | 0 |
| deletion | off | 1.1766 | 1.1766 | 0.6493 | 0.0511 | 1.4794 | 0 | 0 |
| deletion | presence | 1.1766 | 1.1766 | 0.6493 | 0.0511 | 1.4794 | 0 | 0 |
| deletion | bag | 1.1766 | 1.1766 | 0.6493 | 0.0511 | 1.4794 | 0 | 0 |
| deletion | sequence | 0.0795 | 0.1914 | 0.1872 | 0.0333 | 0.8433 | 3 | 0 |

Among 84 fits, 0 had a change in a shared score at stored precision and 0 had a changed prediction digest. Shared scores include signed estimates, prediction SD, full-target PEHE, arm and propensity RMSE, interval hits and warning counts.

## First joint screen

Six draws per row. Each pair shows off / wide. Errors are means, counts are sums. Arm and propensity RMSE use query patients.

| Example | Extra | PEHE | ATE error | Arm RMSE | Propensity RMSE | Hits | Openings |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 0 | 0.2562 / 0.2562 | 0.0944 / 0.0944 | 0.3360 / 0.3360 | 0.0797 / 0.0797 | 5 / 5 | 6 / 6 |
| sparse | 160 | 0.2926 / 0.2513 | 0.1177 / 0.1071 | 0.3424 / 0.3009 | 0.0967 / 0.0786 | 5 / 5 | 6 / 6 |
| dense | 0 | 0.3829 / 0.3829 | 0.0960 / 0.0960 | 0.3635 / 0.3635 | 0.0797 / 0.0797 | 6 / 6 | 6 / 6 |
| dense | 160 | 0.5962 / 0.5801 | 0.1216 / 0.1064 | 0.4362 / 0.3953 | 0.0967 / 0.0847 | 6 / 5 | 6 / 6 |
| product | 0 | 0.4581 / 0.4581 | 0.0764 / 0.0764 | 0.3958 / 0.3958 | 0.0797 / 0.0797 | 6 / 6 | 6 / 6 |
| product | 160 | 0.8702 / 0.4974 | 0.1148 / 0.0785 | 0.5469 / 0.3806 | 0.0967 / 0.0838 | 5 / 6 | 1 / 6 |
| zero | 0 | 0.0833 / 0.0833 | 0.0833 / 0.0833 | 0.2977 / 0.2977 | 0.0797 / 0.0797 | 6 / 6 | 0 / 0 |
| zero | 160 | 0.1147 / 0.0789 | 0.1101 / 0.0789 | 0.3197 / 0.2482 | 0.0967 / 0.0817 | 5 / 5 | 1 / 0 |
| correlated_null | 0 | 0.0540 / 0.0540 | 0.0540 / 0.0540 | 0.1859 / 0.1859 | 0.0917 / 0.0917 | 6 / 6 | 0 / 0 |
| correlated_null | 160 | 0.4348 / 0.0559 | 0.4350 / 0.0543 | 0.8427 / 0.1048 | 0.2028 / 0.0417 | 0 / 6 | 1 / 1 |
| diffuse_binary | 0 | 0.1544 / 0.1561 | 0.0441 / 0.0487 | 0.1544 / 0.1581 | 0.1624 / 0.1670 | 5 / 5 | 1 / 1 |
| diffuse_binary | 160 | 0.1566 / 0.1584 | 0.0447 / 0.0462 | 0.1612 / 0.1647 | 0.1768 / 0.1839 | 5 / 5 | 1 / 0 |

The next table counts reductions across 30 outer folds and averages the number of retained columns. Both out-of-fold errors show off / wide. The last columns count strictly better / worse draws for wide, omitting exact ties.

| Example | Extra | Reduced | Retained | OOF arms | OOF propensity | PEHE | ATE error |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 0 | 0 | 18.0 | 0.3752 / 0.3752 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| sparse | 160 | 30 | 8.2 | 0.4321 / 0.3495 | 0.1111 / 0.0890 | 4 / 2 | 4 / 2 |
| dense | 0 | 0 | 18.0 | 0.4149 / 0.4149 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| dense | 160 | 25 | 36.7 | 0.5017 / 0.4567 | 0.1111 / 0.0956 | 4 / 2 | 5 / 1 |
| product | 0 | 0 | 18.0 | 0.4401 / 0.4401 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| product | 160 | 30 | 8.6 | 0.5355 / 0.3812 | 0.1111 / 0.0948 | 6 / 0 | 5 / 1 |
| zero | 0 | 0 | 18.0 | 0.3203 / 0.3203 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| zero | 160 | 30 | 7.1 | 0.3575 / 0.2773 | 0.1111 / 0.0913 | 5 / 1 | 5 / 1 |
| correlated_null | 0 | 0 | 24.0 | 0.2351 / 0.2351 | 0.1018 / 0.1018 | 0 / 0 | 0 / 0 |
| correlated_null | 160 | 30 | 5.3 | 0.7398 / 0.1721 | 0.2038 / 0.0577 | 6 / 0 | 6 / 0 |
| diffuse_binary | 0 | 6 | 103.3 | 0.1637 / 0.1724 | 0.1684 / 0.1731 | 2 / 4 | 3 / 3 |
| diffuse_binary | 160 | 12 | 174.0 | 0.1684 / 0.1762 | 0.1802 / 0.1866 | 3 / 3 | 3 / 3 |

## Revised joint screen

Six draws per row. Each pair shows off / wide. Errors are means, counts are sums. Arm and propensity RMSE use query patients.

| Example | Extra | PEHE | ATE error | Arm RMSE | Propensity RMSE | Hits | Openings |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 0 | 0.2562 / 0.2562 | 0.0944 / 0.0944 | 0.3360 / 0.3360 | 0.0797 / 0.0797 | 5 / 5 | 6 / 6 |
| sparse | 160 | 0.2926 / 0.2502 | 0.1177 / 0.1070 | 0.3424 / 0.2944 | 0.0967 / 0.0765 | 5 / 6 | 6 / 6 |
| dense | 0 | 0.3829 / 0.3829 | 0.0960 / 0.0960 | 0.3635 / 0.3635 | 0.0797 / 0.0797 | 6 / 6 | 6 / 6 |
| dense | 160 | 0.5962 / 0.5698 | 0.1216 / 0.1059 | 0.4362 / 0.3911 | 0.0967 / 0.0834 | 6 / 6 | 6 / 6 |
| product | 0 | 0.4581 / 0.4581 | 0.0764 / 0.0764 | 0.3958 / 0.3958 | 0.0797 / 0.0797 | 6 / 6 | 6 / 6 |
| product | 160 | 0.8702 / 0.5166 | 0.1148 / 0.0788 | 0.5469 / 0.3870 | 0.0967 / 0.0859 | 5 / 6 | 1 / 5 |
| zero | 0 | 0.0833 / 0.0833 | 0.0833 / 0.0833 | 0.2977 / 0.2977 | 0.0797 / 0.0797 | 6 / 6 | 0 / 0 |
| zero | 160 | 0.1147 / 0.0823 | 0.1101 / 0.0823 | 0.3197 / 0.2440 | 0.0967 / 0.0830 | 5 / 4 | 1 / 0 |
| correlated_null | 0 | 0.0540 / 0.0540 | 0.0540 / 0.0540 | 0.1859 / 0.1859 | 0.0917 / 0.0917 | 6 / 6 | 0 / 0 |
| correlated_null | 160 | 0.4348 / 0.0591 | 0.4350 / 0.0591 | 0.8427 / 0.1033 | 0.2028 / 0.0407 | 0 / 6 | 1 / 0 |
| diffuse_binary | 0 | 0.1544 / 0.1545 | 0.0441 / 0.0435 | 0.1544 / 0.1557 | 0.1624 / 0.1636 | 5 / 5 | 1 / 1 |
| diffuse_binary | 160 | 0.1566 / 0.1564 | 0.0447 / 0.0425 | 0.1612 / 0.1618 | 0.1768 / 0.1788 | 5 / 5 | 1 / 0 |
| product_null | 0 | 0.5701 / 0.5701 | 0.5653 / 0.5653 | 0.9700 / 0.9700 | 0.1691 / 0.1691 | 1 / 1 | 1 / 1 |
| product_null | 160 | 1.0724 / 0.4907 | 1.0724 / 0.4907 | 1.3382 / 0.9114 | 0.2169 / 0.1530 | 0 / 1 | 0 / 0 |

The next table counts reductions across 30 outer folds and averages the number of retained columns. Both out-of-fold errors show off / wide. The last columns count strictly better / worse draws for wide, omitting exact ties.

| Example | Extra | Reduced | Retained | OOF arms | OOF propensity | PEHE | ATE error |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 0 | 0 | 18.0 | 0.3752 / 0.3752 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| sparse | 160 | 30 | 7.9 | 0.4321 / 0.3414 | 0.1111 / 0.0883 | 4 / 2 | 5 / 1 |
| dense | 0 | 0 | 18.0 | 0.4149 / 0.4149 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| dense | 160 | 26 | 31.1 | 0.5017 / 0.4696 | 0.1111 / 0.0971 | 5 / 1 | 4 / 2 |
| product | 0 | 0 | 18.0 | 0.4401 / 0.4401 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| product | 160 | 30 | 8.3 | 0.5355 / 0.3806 | 0.1111 / 0.0978 | 6 / 0 | 5 / 1 |
| zero | 0 | 0 | 18.0 | 0.3203 / 0.3203 | 0.0911 / 0.0911 | 0 / 0 | 0 / 0 |
| zero | 160 | 30 | 6.8 | 0.3575 / 0.2657 | 0.1111 / 0.0923 | 5 / 1 | 5 / 1 |
| correlated_null | 0 | 0 | 24.0 | 0.2351 / 0.2351 | 0.1018 / 0.1018 | 0 / 0 | 0 / 0 |
| correlated_null | 160 | 30 | 4.8 | 0.7398 / 0.1657 | 0.2038 / 0.0555 | 6 / 0 | 6 / 0 |
| diffuse_binary | 0 | 3 | 115.5 | 0.1637 / 0.1676 | 0.1684 / 0.1702 | 4 / 2 | 4 / 2 |
| diffuse_binary | 160 | 3 | 259.5 | 0.1684 / 0.1708 | 0.1802 / 0.1819 | 5 / 1 | 4 / 2 |
| product_null | 0 | 0 | 24.0 | 1.0185 / 1.0185 | 0.1792 / 0.1792 | 0 / 0 | 0 / 0 |
| product_null | 160 | 30 | 5.2 | 1.3543 / 0.9664 | 0.2199 / 0.1628 | 6 / 0 | 6 / 0 |
