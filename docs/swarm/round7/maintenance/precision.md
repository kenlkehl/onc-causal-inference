# Follow-up review of the support correction

These findings arose from a new read-only review of public source after retirement. The reviewer had no access to the Round 7 scenarios or outputs. The two changes concern numeric type conversion and the retired public launcher. The [predeclared public maintenance checks](README.md) and [discrete support comparison](../support_order.md) refer to revision `fb99b854`, before these follow-ups.

## Mixed numeric types

The correction at `fb99b854` makes direct discrete strata distinct in the context and represents an unseen query level by −1. Membership still used NumPy equality. Take integer labels 9,007,199,254,740,992 and 9,007,199,254,740,993. These are 2⁵³ and 2⁵³+1. A float64 query holding the **first** number matched both levels under a mixed comparison. The last assignment won. This created both missed warnings and false alarms depending on which of the two levels was unsupported.

A 56-person toy study with fixed held-out propensities isolated a subgroup of 24 treated patients. A 48-person follow-up study had ten early withdrawals at 40% of the horizon. Switching which label was attached to the affected subgroup reversed the expected query warning in both examples. The original mixed comparisons returned the wrong warning in all four cases. All four studies still correctly withheld the population estimate. The defect was in query membership.

The V3.5 direct scans now match a fitted integer level to a floating query only if the level survives conversion to that type exactly. For integer queries the context level must be integral and within the dtype limits. At revision `849b9f31` matching two floating arrays was unchanged. The [subsequent audit response](../../round7_response/support.md) allows limited roundoff and explicitly rejects infinite query values. These comparisons cannot restore information lost before input. Use distinct small category codes when preparing matrices. Other parts of the pipeline, including the manual matrix digest and numerical features, use float64. The trial also bound each entire payload file separately.

All [nine regressions](../../../../tests/test_round7_support_precision.py) failed on the original copy and passed on the correction. A broader check compared 16,038 query elements from 858 small arrays across 169 ordered dtype pairs to equality of exact integer ratios, including a separate code for missingness. The 66 focused support and legacy checks passed. Both public development input sets used float64 on both sides. The independent generator uses small values. No new fit on an independent study was performed.

## Retired launcher

The retired coordinator originally hashed a roster, reopened it for parsing and then kept the caller's dictionary for the launch. It now reads once, hashes and parses those bytes, takes an independent record from that roster and rejects an unlisted method before creating a job. The two additional [retirement tests](../../../../tests/test_round7_retired.py) failed on the original copy. All 87 focused retirement, evidence, trial and guard tests passed on the corrected copy. This is defense against accidental edits or inconsistent reads in a shared workspace. A shared Unix account still cannot enforce separation from arbitrary code execution.

These test counts cover targeted reruns and overlap the larger regression suites. They provide no additional evidence on the statistical performance of the estimators.
