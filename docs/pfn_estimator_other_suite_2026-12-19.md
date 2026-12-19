# A separate author's development studies

The repository has an independently developed set of simulated studies on branch `swarm/bounds-and-hillclimb`. This comparison uses the **public development** portion at commit `d461ce0`. It is an extra check of the frozen reader and treatment estimator on examples designed by someone else. Only the Tier 1 study builder and three of its dependencies are used. No locked tests, evaluation cohorts, other team's predictions or fitted parameters enter the experiment.

## Plan set before scoring

Use all 37 studies in the public `full_dev` profile. The plan originally described the nominal 1,500 context patients for every study. The actual study builder supplies 500 patients in 3 studies, 1,500 in 29 and 4,000 in 5. Use those native sample sizes. The six studies with text have 600 query patients each and the others have 1,000. They include binary events and continuous outcomes. The [adapter](../scripts/estimator_lab/open_studies.py) discards the study identifier, mechanism, feature names and any information about the simulated laws. It supplies a new patient with only pretreatment measurements. Patients in the context have observed treatments and responses. The adapter does not use a mapping from a measurement to a clinical role. It needs a stable key for measurements taken on different dates and uses that key to group the series.

Use the unchanged [model](../scripts/estimator_lab/README.md) with all provided inputs as the main analysis. For cases with multiple information sources, repeat separately using each available source on its own. For cases with notes, include a second all-input condition enabling the optional [local vocabulary](pfn_estimator_local_terms_2026-12-19.md) and [numeric reader](pfn_estimator_quantities_2026-12-19.md). Use the same context patients, assignments and outcomes in every version. Compare with the factual averages in each treatment group and with the pooled factual average assigned to both arms.

The adapter freezes predictions for each study, records a digest and regenerates the study strictly for scoring. It checks the digest of the factual inputs before and after evaluation. Use the author's query-patient conditional expectations for both arms and their difference. The average target is the mean difference in these same patients. Report binary errors in percentage points. Standardize continuous errors by the SD of the observed responses in that study's context. This unit differs from the known noise scale used elsewhere in this branch.

Use the [same point prediction metrics](pfn_estimator_lab_plan_2026-12-18.md) as the rest of the research branch. The estimator makes no claim of valid confidence intervals for every observational study. The other project's full leaderboard requires standard errors and intervals. This experiment cannot be submitted as an entry to that leaderboard.

## Results

The primary model did better than simple averages on the aggregate. Binary benefit prediction from longitudinal histories was weak, even with substantial true effect variation.

| Outcome and estimator | Patient effect | Average effect | Control | Treated | Calibration | Personalization |
|---|---:|---:|---:|---:|---:|---:|
| Binary, all inputs | 8.09 | 3.68 | 7.27 | 6.86 | 3.58 | 40.8% |
| Binary, observed groups | 13.02 | 9.05 | 21.05 | 19.78 | 5.64 | 0% |
| Binary, pooled mean | 10.79 | 5.36 | 20.52 | 19.65 | 4.27 | 0% |
| Continuous, all inputs | .148 | .040 | .160 | .193 | .049 | 88.7% |
| Continuous, observed groups | .452 | .157 | .774 | .792 | .119 | 0% |
| Continuous, pooled mean | .438 | .110 | .765 | .797 | .105 | 0% |

The first five columns are root mean square errors. Calibration compares predicted and true group means within arms and pools squared discrepancies across both arms. Personalization is the reduction in the within-study squared error of the treatment difference relative to assigning a constant. All 27 binary and 10 continuous studies are included. These are a designed set of stresses, several with related mechanisms. The aggregate is sensitive to their mix.

| Input sources available | Binary studies | Binary personalization | Continuous studies | Continuous personalization |
|---|---:|---:|---:|---:|
| Table | 24 | 50.4% | 7 | 85.5% |
| Notes and time series | 2 | 4.1% | 2 | 93.3% |
| Notes, time series and table | 1 | 20.8% | 1 | 94.4% |

The two binary studies with only notes and time series show different failures.

* In the trajectory study the predicted effect had a standard deviation of 1.61 points, compared with 13.58 for the true conditional difference. Their correlation was .173. Even fitting a single optimal linear rescaling to the answer key could explain only 3.0% of the variation.
* In the study involving negation the standard deviations were 0.56 versus 13.70 points. The correlation was .695, so the analogous ceiling was 48.3%. The actual gain was 5.6%. The mean effect error was +8.55 points. Here the predictions contained information that the magnitude failed to express.

These ceilings are the squared correlations, from projecting the centered truth onto the centered predictions. They are retrospective diagnostics. The software does not use the answers to adjust predictions. The symptoms do not establish whether the reader captured all needed information. Nor does a contrast between two designed studies establish a general difference between endpoint types.

The two additional readers raised the gain on the binary histories alone from 4.14% to 4.47% and reduced it from 20.75% to 20.21% on the single multimodal study. On the continuous histories the corresponding changes were 93.25% to 93.43% and 94.36% to 97.53%. With just the note bodies and dates in the three studies per endpoint that include notes, gains were 2.6% for binary and 61.0% for continuous. Some of the clinical information can live outside the narrative. Keeping access to all available channels is important.


A [separate post-prediction analysis](pfn_estimator_information_2026-12-19.md) estimates how much variation in conditional benefit a population linear function could extract from the same patient vectors. This helps distinguish loss of information in the text reader from difficulty learning which direction matters in a small study.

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
