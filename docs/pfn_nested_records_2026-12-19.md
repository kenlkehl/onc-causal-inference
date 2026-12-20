# Do additional patients help with hidden treatment interactions?

December 19, 2026 · Nested clinical-history study · Development records only

The [binary information analysis](pfn_binary_signal_2026-12-19.md) suggests a reason to compare the same study at two sample sizes. Additional observations should help with weak response signals. They cannot recover facts absent from the patient representation. Here we ask how much benefit comes from having five times as many patients, and whether the answer depends on what the model learned to read.

## Fixed people, different study sizes

Pool six development cancer cohorts. Shuffle their 24,576 context patients and keep 20,480. The smaller study uses the first 4,096 of them. Both predict exactly the same 3,072 held patients. Each person has one observed treatment and outcome per study. The same person may occur in several simulations, so there is only **one collection of patient records** here. Repeated draws measure sensitivity to the simulated equations.

The [design](../scripts/estimator_lab/pooled_studies.py) randomly selects varying measurements from the common documented table. Calibration of the simulation uses the large context for both sizes. Clinical state can influence selection and baseline response. Variation in treatment effect is generated separately by one to three measurements acting together. Each factor can be a step or a smooth transition. Include zero and constant differences as controls. There are 12 designs with different roles, ranges and distributions. Six draw smaller effects and six draw larger effects. Each design contributes five contrasts under randomized and selected treatment. Both study sizes use the same outcomes for the first 4,096 patients.

**Limitations.** Generalizing to another health system or cancer is a different problem. All six populations contribute context and prediction patients. Correlation with cancer type or documentation can therefore help prediction. The variables that alter benefit in these equations need not be the same ones that cause selection. The three-way product is a restricted class of smooth functions. The two effect scales are paired with different simulation parameters, so comparing them does not isolate amplitude.

## Two comparisons

The [first comparison](../scripts/estimator_lab/pooled_panel.py) uses a 64-coordinate learned reader, those coordinates after a fixed random rotation, the reader with a common vocabulary adapted on the first 4,096 histories, and the 70 documented measurements with shuffled columns. It compares a learned study network with the hybrid regression model. These fits cover binary, continuous and RMST endpoints. The [restart checks](../scripts/estimator_lab/pooled_resume.py) verify matching hashes across estimators.

The [numeric extension](../scripts/estimator_lab/pooled_replay.py) fixes the hybrid model and concentrates on **binary outcomes**. All four representations use an 80-coordinate convolutional text reader. Use its output alone and append one of the following.

* The PFN reader trained with numerical amounts.
* The corresponding PFN reader with its amount inputs set to zero.
* A 64-coordinate reader of separately recorded dated series.

The two PFN additions each have 80 features and use the matched training patients and .15 sparsity penalty described in the [amount comparison](pfn_numeric_transfer_2026-12-19.md). All features use one shared historical definition. Context-specific vocabulary coordinates fitted separately in each of the six cohorts would be inconsistent when pooling the rows and are excluded. The numeric extension verifies its simulated studies against the original table comparison before estimating any effects.

The main questions are how much the 20,480-patient context reduces error for two- and three-factor effects, and whether the exact numbers help over the zeroed reader. Check centered effect error as well as CATE, ATE, both arm means and calibration. Check spurious variation under zero or constant effects. Inspect each replication and omission of each in turn. The extension reuses development records, which limits the scope of any performance claim.

## Reproduction

The first comparison requires the earlier learned study network in the research artifact directory. Run the input preparation once. Independent workers can process disjoint index sets.

~~~bash
out=lab/pooled/paired
python -m scripts.estimator_lab.pooled_input research_models/learned_history lab/pooled/checked.npz
python -m scripts.estimator_lab.pooled_panel "$out" {0..11} --methods initial
python -m scripts.estimator_lab.pooled_resume "$out" {0..11}
python -m scripts.estimator_lab.pooled_panel "$out" {0..11} --methods initial ensemble --report "$out/summary"
~~~

Use the [recorded features](pfn_representation_study_2026-12-19.md) and the first comparison's study definitions. The extension locks inputs and code before scoring. Here the lock is `2cd5e6be5bf1b69220c4e6814329c18c3f1801c88ca62f0ee4cfb3140e095bdc`. The final report with the earlier representations needs the full hybrid predictions from the first comparison.

~~~bash
out=lab/reader_work/large_binary
run=(python -m scripts.estimator_lab.pooled_replay "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..11}
"${run[@]}" --frozen "$key" --report "$out/summary"
"${run[@]}" --frozen "$key" --report "$out/paired" --with-original
~~~

## What changed with five times as many patients

The biggest improvements in predicting who benefits came when the effect was large and the reader could represent the variables that defined it. **A study with 20,480 patients still missed most weak interactions.** Average effect estimation and arm calibration improved much more consistently with sample size.

### Binary outcomes

All errors are root mean square errors in percentage points. The two arm calibration columns use groups defined by predicted risk, separately within each study. The gain column measures the fraction of true within-study treatment effect variance recovered after subtracting each study mean. It is one minus the ratio of summed centered squared errors to summed true centered squares. A common prediction scores zero. Stronger studies have more influence on this measure. The rows include all 120 settings for each size, including the zero and constant effects.

| Input to the hybrid | Context | CATE | ATE | Arm risks | Calibration 0 | Calibration 1 | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared text, 64 | 4,096 | 5.56 | 2.09 | 4.79 | 1.73 | 1.88 | 19.9% |
| Shared text, 64 | 20,480 | 5.00 | 1.37 | 4.19 | 1.12 | 1.16 | 30.2% |
| Same 64, rotated | 4,096 | 6.12 | 2.33 | 5.14 | 1.74 | 1.95 | 3.7% |
| Same 64, rotated | 20,480 | 5.68 | 1.69 | 4.74 | 1.43 | 1.48 | 11.3% |
| Shared text, 80 | 4,096 | 4.91 | 1.96 | 4.44 | 1.88 | 2.01 | 39.1% |
| Shared text, 80 | 20,480 | 4.01 | 1.09 | 3.51 | 1.02 | 1.08 | 55.3% |
| Text 80 + PFN, amount hidden | 4,096 | 4.99 | 2.01 | 4.49 | 1.85 | 2.00 | 37.1% |
| Text 80 + PFN, amount hidden | 20,480 | 4.10 | 1.11 | 3.54 | 1.01 | 1.06 | 53.1% |
| Text 80 + PFN, amount supplied | 4,096 | 4.96 | 2.01 | 4.47 | 1.93 | 2.06 | 38.1% |
| Text 80 + PFN, amount supplied | 20,480 | 4.00 | 1.07 | 3.49 | 1.03 | 1.08 | 55.3% |
| Text 80 + recorded series | 4,096 | 4.75 | 1.91 | 4.17 | 1.94 | 2.01 | 43.0% |
| Text 80 + recorded series | 20,480 | 3.86 | 0.96 | 3.03 | 1.00 | 0.99 | 57.9% |
| Documented table | 4,096 | 4.72 | 1.89 | 3.95 | 1.98 | 2.04 | 43.7% |
| Documented table | 20,480 | 3.14 | 0.91 | 2.54 | 1.03 | 1.02 | 72.7% |

The PFN amount input helped a little compared with its amount-hidden control. At 20,480 patients, leaving out each mechanism design in turn gave CATE error reductions of 0.02 to 0.13 points. Compared with using the 80 shared features alone, the range ran from a reduction of 0.11 to an increase of 0.10. Adding the separate series gave lower error than adding this PFN in all twelve omissions. These results concern the **smaller historical PFN** and the common representation without a study vocabulary. They do not settle the [larger reader comparison](pfn_numeric_scale_2026-12-19.md).

### What drove the three-way result?

| Inputs | Two factors, 4,096 → 20,480 | Three factors, 4,096 → 20,480 | Three factors at 20,480, smaller effects | Three factors at 20,480, larger effects |
|---|---:|---:|---:|---:|
| Shared text 80 | 30.1 → 51.9% | 14.4 → 40.0% | −0.2% | 43.3% |
| With PFN, amount hidden | 27.9 → 53.7% | 7.8 → 26.1% | −0.3% | 28.3% |
| With PFN, amount supplied | 28.7 → 55.9% | 7.8 → 27.7% | −0.3% | 30.1% |
| With recorded series | 30.5 → 60.4% | 8.8 → 22.6% | 3.5% | 24.1% |
| Documented table | 22.5 → 66.5% | 0.1 → 44.8% | 0.9% | 48.4% |

For three factors the true within-study standard deviations were 2.35 and 8.16 points in the two groups of six designs. The text model at 20,480 predicted spreads of just 0.17 and 5.69 points. It also predicted a spread of 0.17 points across zero and constant effects. Its restraint protected against false personalization and came at a high cost for subtle differences.

At 4,096, removing design 11 reduced the text model's three-way gain from 14.4% to 0.09%. At 20,480 the range over all omissions was 30.85% to 46.02%. Four of the twelve designs supplied almost all of that gain. These are products of potentially correlated, noncentered functions. Lower-order predictors can carry some of the signal. A positive gain here does not demonstrate reliable discovery of pure three-way interactions in arbitrary embeddings. See the separate [test of combinations of changes over time](pfn_composing_measurements_2026-12-20.md).

### Other endpoints and the learned estimator

The hybrid with the 64 shared text features improved less than the version with the documented measurements. Continuous errors use the simulation's noise scale. RMST errors are percentages of the study horizon. Each entry goes from the smaller study to the larger one.

| Endpoint and input | CATE | ATE | Arm prediction | Calibration 0 | Calibration 1 | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Continuous, text | .230 → .219 | .055 → .048 | .188 → .176 | .046 → .033 | .051 → .036 | 27.6 → 34.1% |
| Continuous, table | .145 → .122 | .042 → .025 | .116 → .085 | .048 → .028 | .050 → .028 | 72.2 → 79.5% |
| RMST, text | 5.14 → 4.79 | 1.48 → 1.14 | 4.39 → 3.98 | 1.30 → .86 | 1.43 → .94 | 27.0 → 34.8% |
| RMST, table | 3.77 → 2.75 | 1.30 → .62 | 3.13 → 2.09 | 1.39 → .78 | 1.51 → .80 | 62.2 → 78.4% |

At 20,480 the learned study network and hybrid were close on the 64 text features. The network's CATE errors were 5.03 points, .223 noise units and 4.87% of horizon. On the table, they were 3.54, .159 and 3.29 versus 3.14, .122 and 2.75 for the hybrid. The network had slightly lower table ATE error for binary and RMST and higher error for continuous. There is no compelling reason here to replace the hybrid across endpoints.
