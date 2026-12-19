# A separate author's development studies

The repository has an independently developed set of simulated studies on branch `swarm/bounds-and-hillclimb`. This comparison uses the **public development** portion at commit `d461ce0`. It is an extra check of the frozen reader and treatment estimator on examples designed by someone else. Only the Tier 1 study builder and three of its dependencies are used. No locked tests, evaluation cohorts, other team's predictions or fitted parameters enter the experiment.

## Plan set before scoring

Use all 37 studies in the public `full_dev` profile. They have 1,500 context patients each. They include binary events and continuous outcomes. The [adapter](../scripts/estimator_lab/open_studies.py) discards the study identifier, mechanism, feature names and any information about the simulated laws. It supplies a new patient with only pretreatment measurements. Patients in the context have observed treatments and responses. The adapter does not use a mapping from a measurement to a clinical role. It needs a stable key for measurements taken on different dates and uses that key to group the series.

Use the unchanged [model](../scripts/estimator_lab/README.md) with all provided inputs as the main analysis. For cases with multiple information sources, repeat separately using each available source on its own. For cases with notes, include a second all-input condition enabling the optional [local vocabulary](pfn_estimator_local_terms_2026-12-19.md) and [numeric reader](pfn_estimator_quantities_2026-12-19.md). Use the same context patients, assignments and outcomes in every version. Compare with the factual averages in each treatment group and with the pooled factual average assigned to both arms.

The adapter freezes predictions for each study, records a digest and regenerates the study strictly for scoring. It checks the digest of the factual inputs before and after evaluation. Use the author's query-patient conditional expectations for both arms and their difference. The average target is the mean difference in these same patients. Report binary errors in percentage points. Standardize continuous errors by the SD of the observed responses in that study's context. This unit differs from the known noise scale used elsewhere in this branch.

Use the [same point prediction metrics](pfn_estimator_lab_plan_2026-12-18.md) as the rest of the research branch. The estimator makes no claim of valid confidence intervals for every observational study. The other project's full leaderboard requires standard errors and intervals. This experiment cannot be submitted as an entry to that leaderboard.


## Reproduction

This optional comparison requires the separate local commit above. From the research checkout root, make a local copy of exactly the four development files. The program checks each file against the expected digest. The inference and other evaluation commands do not require this separate checkout.

~~~bash
mkdir -p lab/other
git archive d461ce0 benchmarks/swarm_bench_v1/{schema,dgp_core,oracles,tier1_dev}.py | tar -xf - -C lab/other
model=research_models/study_effects
frozen=$(sha256sum "$model/model.json" | cut -d' ' -f1)
for part in {0..3}
do
    python -m scripts.estimator_lab.open_studies "$part" --bundle "$model" --frozen "$frozen"
done
python -m scripts.estimator_lab.open_studies --bundle "$model" --frozen "$frozen"
~~~
