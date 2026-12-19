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
