# Encounter representation in V3.5

The prediction map uses the encounter histories in one training split. The caller slices those histories before calling `fit_encounter_features(train, mode=...)`. The fitted object retains selected terms, column indices, means and scales. Only the encounter field is read. No labels, study metadata, query statistics or global vocabulary enter the fit. A transformed row depends only on that row and the fitted object. The caller controls the split boundary. Reusing an outer map for an inner split would isolate the outer holdout only.

## Inputs and cumulative views

| Mode | New information | Maximum added columns |
| --- | --- | ---: |
| `off` | None | 0 |
| `presence` | Feed availability, utilization, service dates and missing or empty field patterns | 24 |
| `bag` | Distinct settings and codes, code burden and per-term visit counts | 25 |
| `sequence` | Per-term position and latest age, plus adjacent-date overlap by source | 43 |

A later mode preserves all earlier names, groups and values in the same order. The maximum is 92 columns before pruning. No observed training feeds means zero columns, even if all queries have visits. All-empty training feeds alone also have no variation. A mix of absent and observed-empty feeds identifies the availability indicator.

**Observation states.** A missing feed sets the feed indicator to zero and leaves other cells undefined. An observed-empty feed has a positive feed indicator, no visits and known zero content counts. With visits, the map records the populated indicator, log counts of visits and unique service dates, log days since the last visit, log span and last gap, and the fraction of visits within 30 days of index. All logs of nonnegative counts and durations use `log1p`. A single service date has zero span and gap. Availability dates establish eligibility in the input contract. All timing features use service dates.

Five separate states track unavailable setting, unavailable diagnoses, unavailable procedures, observed-empty diagnoses and observed-empty procedures. Each contributes its visit fraction, its fraction on the last service date and the mean relative position of visits with that state. The position is zero when the state never occurs. A separate fraction counts simultaneous unavailability of both coding systems.

**Unordered content.** Setting labels retain exact spelling. ICD-10-CM and CPT strings are uppercased and periods removed, with leading zeros preserved. Their namespaces are separate. Only a set of normalized codes per system per visit enters the map. The same code in two visits contributes twice, including visits on one date. Each visit contributes at most one occurrence of each diagnosis prefix. The five burden measures count distinct settings, diagnoses and procedures, and the sums of per-visit distinct diagnosis and procedure counts. They include unselected terms. Term features count visits containing that term. A fully unavailable source has undefined counts. Partially observed sources count only observed entries with separate missingness features. No count is extrapolated to the missing portion.

**Timing.** For a visit with `b` earlier visits and `t` visits tied on its day, the centered relative position is `(2*b + t - n) / max(1, n-1)` for `n` visits. Each retained term contributes the average of these positions over its visits and the log age of its latest occurrence. These are undefined when it never occurs. For each of setting, diagnosis and procedure, union the observed sets within a service date. For consecutive dates with two nonempty sets, compute their Jaccard overlap as intersection size divided by union size, then average these values. Skip an ineligible pair without bridging across its date. No qualifying pairs means undefined overlap. The overlap summaries use the entire row-local content, including terms outside the vocabulary. Neither input tuple order nor any within-day ordering enters this calculation.

## Fold-local selection and scaling

For `m` patients with visits, the vocabulary has up to `min(20, max(8, ceil(sqrt(m))))` slots. Terms require support in at least `max(1, ceil(0.02*m))` distinct training patients. Diagnosis prefixes use the first three normalized characters when at least two distinct training diagnoses share that prefix. This is a string pooling rule with no codebook or numeric interpretation. There is no CPT prefix grouping.

The initial shares for setting, diagnosis, procedure and diagnosis prefix are 1, 2, 2 and 1 parts out of six, rounded down. Common terms receive priority. When a diagnosis or procedure share has at least four slots and more eligible terms than slots, two slots in that share diversify patient prevalence. For each of the two slots, choose the term whose patient count is farthest from the closest count already selected in that source. Remaining slots across all sources go to the most frequent eligible terms. Equal priorities resolve by descending support, source order and normalized text. Ties can change which identities survive a relabeling. No numeric meaning, sequence position or code severity is inferred from the spelling.

Remove columns with training standard deviation at most `1e-10` among defined values. In the prediction view `transform`, center on the defined training mean, impute undefined cells to that mean and divide by the training standard deviation floored at 0.2. Increase all divisors within each group equally as needed to cap the sum of training variances at 6, 8 and 8 for presence, bag and sequence respectively. This limits the influence of many columns on distance and penalized fits. Tree splits and standardized screens may still respond to noise. Clip standardized values to ±6. The separate `support_values` method returns the same selected columns before centering, imputation or clipping. Undefined measurements stay `NaN` and recorded zeros remain zero. This gives empirical support scans a view of missingness, without filling in evidence for an unobserved source.

Memory is proportional to the training vocabulary, one patient's history and the bounded dense matrix. There is no patient-by-vocabulary dense expansion and no pairwise code matrix. After fitting, only the bounded selected vocabulary is retained. Work consists of passes over the supplied visits and codes, sorting distinct dates within patient, selection from patient-frequency counts and bounded per-row arithmetic.

## Development decisions

These choices were made on invented histories and evaluated with a fixed linear model. RMSE denotes root mean squared error. The exploratory trials below preceded the runnable comparison of the final alternatives. They did not use the complete estimator or a benchmark.

- A two-repeat pilot with seeds 1201–1202 exposed a collision after matching counts, average positions and latest dates. Adjacent overlap reduced outcome RMSE from 1.51 to 1.09. A second collision after matching latest missingness and total fractions motivated adding the position of each missingness state. The pilot version reduced RMSE from 1.51 to 1.08. The final version averages over flagged visits.
- The pilot also compared removing diagnosis prefixes and collapsing duplicate columns, including sign reversals. Removing prefixes hurt prediction with many unseen diagnosis descendants. Collapsing duplicates offered little gain on unrelated encounters and could force an arbitrary choice between measurements that agree only in training.
- Further trials varied the number of count and timing terms between 8 and 48 and tested group variance limits. They also scaled either all columns or only the additional count columns by one half or one third. With seeds 1301–1306, selecting 48 terms for counts and eight for timing lowered outcome RMSE on an isolated less frequent procedure from 1.53 to 1.12 relative to the initial square-root budget. For irrelevant histories it raised RMSE from 1.07 to 1.13. Simply expanding the vocabulary still failed after doubling common procedure distractors. Separate group caps leave low-variance groups unchanged.
- Exploratory seeds 1351–1354 compared reserving a slot for a least common eligible term with adding the largest negative log frequency among a patient’s eligible codes. Both could recover a distinctly less common procedure. The latter would require storing frequencies for a much larger vocabulary. Seeds 1361–1366 varied how many slots covered different prevalence levels, from zero to three, using 12–20 total terms and group variance limits of 4 and 8 for content and timing. Two slots leave at least half of each eligible source allocation for common terms. Keeping the same terms for counts and timing lets a frequently recorded code carry temporal information even when its count never changes. The smaller group limit reduced irrelevant variation but tended to attenuate informative features.

## Held-out proxy results

The runnable check uses six further seeds, 2111–2116, with 360 independent rows per seed and three equal folds. `W` is a standard normal baseline available in every model. A standardized binary variable `X` is encoded to varying degrees in the encounter records. In `null`, `X` is identically zero. The simulated treatment and continuous outcome follow

```text
Pr(A=1) = logistic(0.75 W + 0.9 X)
Y = 0.6 A + 0.8 W + X + independent standard normal noise
```

The two nuisance regressions are ordinary ridge fits with penalty 0.1 times training size, an unpenalized intercept and unpenalized `W`. The linear treatment prediction is clipped to [0.025, 0.975]. Regress the held-out outcome residuals on the held-out treatment residuals through the origin to estimate the constant effect. In each fold the code also checks that a query transformed alone agrees exactly with the same row in a mixed batch and that adding held-out rows leaves training features unchanged.

- `order` compares `BAAABBBA` with `BBBAAABA`. The same terms have identical counts, last dates and adjacent overlap. Only mean ordinal positions differ. `age` compares `ABBA` with `BAAB`, matching counts, mean positions and overlap. `transition` compares `ABBAAB` with `BAABAB`, matching counts, mean positions and last dates. `repeat` changes the frequencies of the same two terms.
- `feed` contrasts a missing feed with an observed empty feed. `partial` changes which of the last two dates lacks a diagnosis field. `interior` moves the missing field between the two earliest dates. The other diagnosis fields are observed-empty. `null` adds independent feed and field missingness, dates, settings and codes.
- `wide`, `wide_order` and `wide_partial` mix an exact code, a change of order or a change in missingness position with unrelated content. The distractors include three draws per visit from 100,000 possible diagnosis strings and a rotating set of procedures. `icd3` encodes the signal in a diagnosis prefix with independently drawn suffixes.
- `rare` adds an informative procedure among 32 more common procedure types. Its nominal incidence is 20%, varied to 7% and 29% for `rare_low` and `rare_high`. `rare_wide` doubles the number of common types and draws per visit. `crowded` additionally supplies 90 procedure types of similar prevalence to the signal.
- `reverse` inverts the relationship between feed availability and risk on held-out rows only. `drop` removes the entire feed on held-out rows after a fully observed training feed.

### Raw summary

Each cell gives **treatment Brier loss / outcome RMSE / effect RMSE**. The first two use held-out predictions. Effect error is relative to 0.6 and aggregated across six repetitions. Width is the average number of retained sequence columns, including earlier groups.

| Case | Width | Off | Presence | Bag | Sequence |
| --- | ---: | --- | --- | --- | --- |
| `order` | 2.0 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0676 / 0.1028 |
| `age` | 2.0 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0676 / 0.1028 |
| `repeat` | 5.0 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0676 / 0.1028 | 0.1901 / 1.0665 / 0.1014 |
| `transition` | 1.0 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.1931 / 1.1139 / 0.1648 |
| `feed` | 1.0 | 0.2269 / 1.5529 / 0.9075 | 0.1904 / 1.0710 / 0.1068 | 0.1904 / 1.0710 / 0.1068 | 0.1904 / 1.0710 / 0.1068 |
| `partial` | 4.0 | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0668 / 0.1018 | 0.1901 / 1.0668 / 0.1018 | 0.1901 / 1.0668 / 0.1018 |
| `interior` | 2.0 | 0.2269 / 1.5529 / 0.9075 | 0.1903 / 1.0692 / 0.1047 | 0.1903 / 1.0692 / 0.1047 | 0.1903 / 1.0692 / 0.1047 |
| `null` | 62.8 | 0.2197 / 1.0648 / 0.0860 | 0.2251 / 1.0742 / 0.0708 | 0.2313 / 1.0834 / 0.0897 | 0.2408 / 1.0997 / 0.0975 |
| `wide` | 57.2 | 0.2269 / 1.5529 / 0.9075 | 0.2310 / 1.5761 / 0.9384 | 0.2004 / 1.1055 / 0.1454 | 0.2095 / 1.1258 / 0.1666 |
| `wide_order` | 50.2 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.2362 / 1.5968 / 0.9219 | 0.2037 / 1.1315 / 0.1304 |
| `wide_partial` | 54.0 | 0.2269 / 1.5529 / 0.9075 | 0.1904 / 1.0710 / 0.1068 | 0.1997 / 1.1050 / 0.1275 | 0.2049 / 1.1230 / 0.1322 |
| `icd3` | 56.8 | 0.2269 / 1.5529 / 0.9075 | 0.2306 / 1.5608 / 0.8901 | 0.2036 / 1.0920 / 0.1312 | 0.2081 / 1.1297 / 0.1145 |
| `rare` | 58.4 | 0.2270 / 1.5519 / 0.8517 | 0.2280 / 1.5685 / 0.8654 | 0.2093 / 1.1197 / 0.1603 | 0.2218 / 1.1410 / 0.1867 |
| `rare_low` | 58.4 | 0.2232 / 1.5518 / 0.6543 | 0.2242 / 1.5706 / 0.6667 | 0.2161 / 1.1317 / 0.1120 | 0.2273 / 1.1526 / 0.1220 |
| `rare_high` | 58.4 | 0.2252 / 1.5651 / 0.9555 | 0.2288 / 1.5843 / 0.9691 | 0.2043 / 1.1420 / 0.1999 | 0.2164 / 1.1650 / 0.1904 |
| `rare_wide` | 58.1 | 0.2270 / 1.5519 / 0.8517 | 0.2296 / 1.5525 / 0.8376 | 0.2083 / 1.1180 / 0.1723 | 0.2213 / 1.1528 / 0.1649 |
| `crowded` | 58.1 | 0.2270 / 1.5519 / 0.8517 | 0.2298 / 1.5606 / 0.8642 | 0.2384 / 1.5879 / 0.8393 | 0.2464 / 1.6283 / 0.8506 |
| `reverse` | 1.0 | 0.2269 / 1.5529 / 0.9075 | 0.3215 / 2.3932 / 2.1910 | 0.3215 / 2.3932 / 2.1910 | 0.3215 / 2.3932 / 2.1910 |
| `drop` | 2.0 | 0.2269 / 1.5529 / 0.9075 | 0.2269 / 1.5529 / 0.9075 | 0.2263 / 1.5484 / 0.8987 | 0.2263 / 1.5484 / 0.8987 |

### Comparator checks

The following values are held-out outcome RMSE. `small` uses up to eight terms with source shares. `head` uses the same budget and shares as the chosen map with only the most common terms per source. `broad` uses up to 48 terms globally by prevalence. `uncapped` removes the group variance limits while retaining the other scales. The script prints all metrics for every view.

| Case | Small | Head | Broad | Uncapped | Sequence |
| --- | ---: | ---: | ---: | ---: | ---: |
| `null` | 1.0954 | 1.1036 | 1.1268 | 1.1105 | 1.0997 |
| `wide` | 1.1079 | 1.1211 | 1.1977 | 1.1345 | 1.1258 |
| `wide_order` | 1.0925 | 1.1275 | 1.1750 | 1.1380 | 1.1315 |
| `wide_partial` | 1.1105 | 1.1268 | 1.1431 | 1.1369 | 1.1230 |
| `icd3` | 1.1039 | 1.1267 | 1.2059 | 1.1425 | 1.1297 |
| `rare` | 1.5464 | 1.5632 | 1.2759 | 1.1403 | 1.1410 |
| `rare_low` | 1.5936 | 1.6030 | 1.6270 | 1.1407 | 1.1526 |
| `rare_high` | 1.5349 | 1.5729 | 1.2675 | 1.1628 | 1.1650 |
| `rare_wide` | 1.5651 | 1.5940 | 1.6298 | 1.1590 | 1.1528 |
| `crowded` | 1.5904 | 1.6249 | 1.6480 | 1.6483 | 1.6283 |

The next comparison removes columns from the fitted sequence representation while keeping the remaining scales fixed. Cells use the same Brier loss / outcome RMSE / effect RMSE order as the raw summary.

| Case | Removed component | Reduced view | Sequence |
| --- | --- | --- | --- |
| `order` | `no_order` | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0676 / 0.1028 |
| `age` | `no_age` | 0.2269 / 1.5529 / 0.9075 | 0.1901 / 1.0676 / 0.1028 |
| `transition` | `no_overlap` | 0.2269 / 1.5529 / 0.9075 | 0.1931 / 1.1139 / 0.1648 |
| `interior` | `no_position` | 0.2269 / 1.5529 / 0.9075 | 0.1903 / 1.0692 / 0.1047 |
| `wide_partial` | `no_position` | 0.2422 / 1.6238 / 0.8886 | 0.2049 / 1.1230 / 0.1322 |
| `icd3` | `no_icd3` | 0.2514 / 1.6319 / 0.8904 | 0.2081 / 1.1297 / 0.1145 |

**Limits.** The fixed feature budget can lose a signal among many equally prevalent alternatives. Additional dimensions cost accuracy on the null case, and the smaller view sometimes gives the best prediction. A disappearing feed cannot recover unobserved codes. A reversal of the missingness association was worse than ignoring encounters and can occur even when marginal feed prevalence looks familiar. These checks exercise the representation and a particular simple learner. They do not establish transportability, clinical validity, identification, interval coverage or performance of the full causal pipeline.

## Reproduction

From the project root in an environment containing the project dependencies, run the following commands. The final command times fitting 800 rows and transforming 1,000 rows of ten visits with five codes each. A single CPU run took about 0.08 s per operation here. Timing depends on the machine.

```bash
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_round8_encounter_features.py
python docs/swarm/round8/representation_probe.py
python docs/swarm/round8/representation_probe.py --timing
```
