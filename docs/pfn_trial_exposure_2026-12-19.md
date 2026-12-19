# How many patient responses does it take to organize a text embedding?

December 19, 2026 · Exploratory study on unsealed synthetic records

A [previous comparison](pfn_rotation_control_2026-12-19.md) found that the same encoded patient history could be much more useful if its output coordinates were chosen using **other patients' observed treatment outcomes**. The full projection used 1,536 distinct trials for each person. Such a collection is easy to simulate and would be unusual in an institutional data warehouse.

## What this experiment measures

Start with two frozen sequence encoders. Each gives a 128-dimensional summary of a patient's prior notes. Use historical patients to learn 80 directions through this space. These directions are anonymous. For example, a characteristic such as declining physical function may manifest through many phrases and many encoder outputs. If the characteristic influences response or overall prognosis in some past studies, then the correlation pattern between the outputs and past responses may help isolate it. No trial identities or trial responses enter the new patient's features.

The first reader was itself trained on thousands of independent synthetic tasks. It uses the same 64 local features as the original reader, including knowledge from earlier trials. The exposure budget in this comparison applies **only to learning a new projection**. The second reader was trained on [paired medical records](pfn_cross_record_learning_2026-12-19.md). Its local features come from [unlabeled phrases](pfn_unlabeled_words_2026-12-19.md). For this reader the budget covers all the treatment and response information in the representation. In both comparisons the study estimator is unchanged. It still uses a treatment and an observed response for each context patient and a combination rule learned across separate studies.

## Balanced allocation

Choose two disjoint random panels of 128 trial questions from the independent historical bank. Use each of the 84,945 historical people in **one, eight or all 128 questions** per panel. The one-question sample is a subset of the eight-question one. Use shuffled assignments balanced within each historical cohort and separately within the reference partition. In each condition there are 80,697 patients for estimating associations and 4,248 independent people for centering trial responses. With one response per person the average question therefore has about 630 people contributing to the direction estimate and 33 providing the reference mean. Eight responses raise those counts to about 5,044 and 266.

For each randomized trial take the centered response and its product with a sign indicating the assigned treatment. Under fair independent randomization, these give information about the midpoint of the two arm means and half their difference. Remove cohort means. Estimate associations with the standardized patient embeddings using only the observed entries for each question. Learn a sparse basis from the associations, using the first common penalty in a fixed decreasing list that yields 80 usable directions for both encoders.

Estimate the same six development patient panels for each projection. Compare with orientations learned from the full 1,536 trial panel and with orientations based on words alone. The full panel contains the smaller panels. It differs in question diversity as well as responses per question. The most direct comparisons are within each 128-question panel. The paired encoders and the examples for estimating treatment effects are held fixed, and evaluation uses none of the people from the projection fitting stage.

One response per historical patient still represents a favorable setting. Each trial question spans multiple populations and each source uses standardized clinical text. In a real collection, trial membership can depend on the diagnosis and treatment eligibility. Weak historical resemblance to the future study would make transfer harder.

## Running it

The [driver](../scripts/estimator_lab/history_exposure.py) uses the original historical archives and the [masked fitting code](../oci/learned_axes/limited.py). [Tests](../tests/test_history_exposure.py) check exact budgets, masking, nested samples and the exclusion of all other potential entries. Replacing every unavailable treatment and response leaves the training arrays unchanged.

~~~bash
w=lab/reader_work
dest=$w/exposure
python -m scripts.estimator_lab.history_exposure fit "$dest"
python -m scripts.estimator_lab.history_exposure export "$dest"
limited=(view_exposure_base_{0,1}_{1,8,128}+view_local
         view_exposure_cold_{0,1}_{1,8,128}+view_unlabeled_phrase
         view_cold_trial+view_unlabeled_phrase)
fixed=(learned_fusion view_base_{trial,lexical}+view_local view_cold_lexical+view_unlabeled_phrase)
panel=(python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5})
"${panel[@]}" --paths "$dest/values/develop" "$w"/{recorded,foreground,aligned/trial/values}/develop \
    --views "${limited[@]}"
"${panel[@]}" --views "${fixed[@]}" "${limited[@]}" --report "$dest/summary"
~~~
