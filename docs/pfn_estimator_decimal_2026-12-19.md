# Decimal measurements in the supplemental chart experiment

December 19, 2026 · After the [comparison freeze](pfn_estimator_lock_2026-12-19.json), before any prediction with the indirect or adapted chart inputs

The melanoma writer sheet contains the values 2.1 mm and 0.8 mm in the two descriptions of tumor thickness. The original instruction parser rejects every internal period. It stopped preparation at this cohort. The ordinary chart inputs, numerical studies, estimator and scoring code are unaffected.

We retain the [planned intervention](pfn_estimator_confirmation_2026-12-18.md) by allowing a full stop between two digits in the descriptions. Keep every character of the decimal number when matching both descriptions. In particular, a sentence describing 2.0 mm can survive. The [supplementary loader](../scripts/estimator_lab/chart_decimals.py) uses the original sentence deletion routine, patient selection, text encoder and vocabulary extension. It records its own digest and the digest of the instruction sheet with the input matrix. Only melanoma uses the new loader. It produces the same list of terms as the original parser for all eleven other development and comparison cohorts. Tests also cover extra sentences and an unrequested measurement.

* The SHA-256 of the supplemental loader is `43ab598d279a4be2a032ffd4564a26ae08c7f1c95bfc702c1a311ffa31ee8135`.
* The original comparison identifier remains `7b0b18963595732a18b6c45dc0378c7995232b072ac2c1fe5564e060c678ab96`.

For the indirect condition, use indices 0, 1, 2, 4 and 5 with the original loader. For index 3 use the command below. Both commands expect `DESIGN` to contain the per-cohort writer instructions. Input files are synthetic pretreatment records from the unsealed training partition.

~~~bash
model=research_models/study_effects
sha=$(sha256sum "$model/model.json" | cut -d ' ' -f1)
python -m scripts.estimator_lab.chart_inputs "$model" 0 1 2 4 5 --auxiliary indirect --design "$DESIGN" --frozen "$sha"
python -m scripts.estimator_lab.chart_decimals "$model" 3 --design "$DESIGN" --frozen "$sha"
~~~
