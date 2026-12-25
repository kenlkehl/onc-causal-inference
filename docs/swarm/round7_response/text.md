# Optional phrase features and joint treatment warnings

The changes below apply only to experimental options. They were developed on public and invented data after the independent trial was retired.

## Missing words within a topic

The original code checked whether **any** topic in a patient's row was known. An exact mention of an unrelated topic could prevent transfer and leave a nonzero score on a topic with no evidence. The aggregate transfer count was zero on the retired cases. Its cause on every individual row cannot be established from that counter.

The revised code masks each factor separately when fitting and projecting. A neutral zero can mean either no evidence or opposing evidence. A separate mask distinguishes them. Learn each signed association using patients with evidence on the corresponding axis. Transfer using only unseen statements and only on axes lacking direct evidence. A training vocabulary still needs multiple phrases on each side to support a direction. Neither the support tests nor the training vocabulary use the soft projections as observed facts.

In the [two-topic check](../../../tests/test_round7_axis_transport.py), the documented topic was unchanged on all seven queries. Only the two queries with novel, informative statements changed. An unrelated zero vector, empty history and a row with no novel wording remained neutral on their missing axes. The test uses invented vectors. It checks routing and independence from neighboring queries, without assuming clinical accuracy of the encoder.

## Timing, values and categories

The undated union of statements lost the direction of a change. There were already separate lexical recency features, dated measurements and temporal features elsewhere in V3.5. The new phrase basis retains the union and adds distinct latest-day and earlier-day views where available in training and allowed by the cadence setting. Duplicate notes and same-day permutations do not create an ordering. The support screens still use undated membership. The new views do not model arbitrary visit order or time intervals.

Standalone phrase parsing now uses the same pre-index and finite-value checks as a full study. The earlier direct helper could include a future laboratory measurement. The original full pipeline rejected it.

The numeric view now uses the shared guarded quantity parser, including physical family and comparison sign. It recognizes spelled length units and uses nearby word anchors for a single recognized measurement. The worked distance paraphrases agree in centimeters. A mass concentration, molar concentration and inequality threshold retain separate keys. Aliases are approximate, similar contexts can refer to different measurements and unlike units cannot generally be converted without knowing the analyte. The regular numeric pathway also uses learned similarity across masked clauses.

A repeated eigenvalue identifies a space of contrasts. Projecting the ordered vocabulary coordinates into that space provides reproducible axes without discarding the space. The balanced three-state example retains two contrasts. Individual orientations remain conventional. Vocabulary changes and the noise and dimensionality thresholds can still affect inclusion.

## Evidence about support

A tied optimal variance split now contributes both sides of each maximizing split to the test family. The symmetric three-level check has four groups and eight arm tests.

A query with an unseen topic may still satisfy the measurement restriction of a detected support gap. Record that possibility under `query_joint_advisory`. Only direct matches from this optional screen contribute to `query_joint_warning` and the combined unsupported mask. A missing lexical vocabulary or disagreement between equivalent training predicates is ambiguous. A direct match elsewhere takes priority. The [joint](../../../tests/test_joint_support.py) and [independent-topic](../../../tests/test_round7_diffuse.py) tests now check the two masks separately. Neither query mask changes the population decision. An unfamiliar patient remains an extrapolation concern even when no hard warning is issued.

The [new checks](../../../tests/test_round7_text_revision.py) cover ordering, a rotated repeated eigenspace, typed measurements, invalid timestamps and values, tied cutoffs, and evidence versus ambiguity. They do not establish the true rate of false alarms.
