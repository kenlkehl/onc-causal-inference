# Study-specific treatment predictions from pretreatment histories

Research weights for synthetic experiments. Use the [worked example](../../scripts/estimator_lab/README.md) to make predictions on a new study. All model files live here. The default reader uses dated text, requires no list of clinical traits and runs locally. See the [training recipe](../../docs/pfn_estimator_rebuild_2026-12-19.md) and [study distribution](../../docs/pfn_estimator_distribution_2026-12-19.md). The files contain learned parameters and vocabulary statistics. They contain no patient histories.

## Decision before the transfer test

On December 19 we chose the full randomized training mixture, including studies with limited treatment support, and applied [a restraint on variation in binary treatment effects](../../docs/pfn_estimator_guard_2026-12-19.md). Continuous outcomes and restricted mean survival times use the original learned combination. The default chart input combines a neural reader with recurring word patterns and visit timing. Other input options allow separate sensitivity analyses.

We gave stability under limited support extra weight. Among 774 stopping studies with fewer than 125 patients in one arm, supplementing training reduced the paired mean learning objective by 0.00273 (standard error 0.00072) with the restraint held fixed. In the other 3,251 studies the change was +0.00017 (0.00015). The restraint is itself a trade. Among 1,591 binary stopping studies it **increased** the average loss for centered effects by 0.00077 (0.00026) on the learning scale. It reduced severe false variation in a separate development exercise with strong treatment imbalance. We will include the unrestricted version as a sensitivity analysis. The stopping sample has already influenced training and selection. None of these estimates measures performance on a new population.

The [comparison plan](../../docs/pfn_estimator_confirmation_2026-12-18.md) and [manifest](../../docs/pfn_estimator_lock_2026-12-19.json) specify the transfer test. Internal identifiers follow.

* SHA-256 of `model.json` is `478033eeda9c709c5431057750caf9856525d5eb255b477e83fa7f34aa834aac`.
* The comparison identifier is `7b0b18963595732a18b6c45dc0378c7995232b072ac2c1fe5564e060c678ab96`.

This candidate is for methodological research. Observed endpoints alone cannot establish that all confounding is measured, that both treatments are accessible for each patient, or that censoring is ignorable.
