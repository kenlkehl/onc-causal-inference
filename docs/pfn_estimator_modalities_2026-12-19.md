# A controlled comparison of additional clinical observations

Giving a treatment estimator both notes and [learned numeric histories](pfn_estimator_series_2026-12-19.md) improved prediction across six development populations. Does the advantage come from the information in dates and values alone? Can a stronger text encoder use the same complementary information?

### Keeping each comparison interpretable

Give all estimators the same 4,096 context patients, the same 512 other patients per cohort, and the same factual outcomes, assignments and follow-up. Use the same cross-study regression. Score the same five effect laws per cancer and endpoint. Repeat after removing sentences that convey prescribed findings. The six cancers are development data. These tests follow the original result and share all the same people.

The [assembly step](../scripts/estimator_lab/paired_modalities.py) checks patient order and uses context measurements to choose the recently observed channels. New treatment outcomes play no role in the choice.

1. Start with the compact text reader. It has 64 shared and 64 local features.
2. Add 64 measurements without a neural time-series model. Take the 32 channels observed for the most context patients. Use the most recent value and time for each channel. Average measurements tied for most recent day. Fill missing measurements with the context mean of the observed latest values. For a constant channel such as repeated occurrences of a code, use the logarithm of one plus the number of observations. Encode recency as one divided by one plus the logarithm of one plus age in days. Assign zero recency when no record exists.
3. Instead, append the 64 learned features of all the numeric histories. They receive up to 90 channels, and can use the whole trajectory. This holds the output width constant while varying both the source of the information within the record and how it is summarized.
4. Append the same 64 neural measurements to two larger text encoders. One uses the [within-cohort assignment and response objective](pfn_estimator_within_study_2026-12-19.md), trained on 72,203 historical patients. The second also learns to predict [directions of repeatable patient differences](pfn_estimator_parallel_2026-12-19.md) from historical responses.

Each study has different measured characteristics. This design cannot establish how much information is available in the numeric record at another site. The most recent measurements and the learned numeric histories have different inductive assumptions. Neither receives a list of the relevant channels or the roles of any features in the treatment model.

## Reproduction

After exporting the compact, larger and repeated-trial readers and learned numeric representations, run the following.

~~~bash
python -u -m scripts.estimator_lab.paired_modalities lab/neural/jointHistory
python -u -m scripts.estimator_lab.neural_panel lab/neural/jointHistory/values lab/neural/jointHistory/scores {0..5} --groups develop indirect --views learned_recent learned_larger learned_repeated --reference
python -u -m scripts.estimator_lab.neural_panel lab/neural/jointHistory/values lab/neural/jointHistory/scores {0..5} --groups develop indirect --views learned_recent learned_larger learned_repeated --reference --report lab/neural/jointHistory/six
~~~

Compare with the [compact comparison](pfn_estimator_series_2026-12-19.md) and the same larger readers alone. The run includes the earlier hybrid reader as a separate reference.
