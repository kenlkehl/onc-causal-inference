# Measurement classifier for the research reader

The frozen tagger uses a masked number's 384-dimensional language representation to assign one of 38 anonymous identifiers or decline a match. It was trained from same-patient, same-day, same-value coincidences between synthetic notes and synthetic records. The label order corresponds to lexical order in the research fit. No individual records, channel names or historical trial labels are present in the export.

See the [numeric inference instructions](../../docs/pfn_numeric_inference_2026-12-19.md#adding-dates-and-repeated-measurements). The model is optional. It has only been tested in simulations and can mistake the identity, timing or units of a measurement.

To reproduce this package after training the [measurement tagger](../../docs/pfn_cross_record_learning_2026-12-19.md), run

~~~bash
python -m scripts.estimator_lab.export_mentions lab/reader_work/matched/tagger.pt \
    research_models/learned_numbers output/learned_mentions
~~~

The exporter checks that the historical anchors were computed with the same tokenizer and language encoder. It writes a tensor state dictionary and a manifest of the models needed to interpret it.
