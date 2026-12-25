"""Model-free regression using independent finite product tables."""

from itertools import product

import numpy as np

from oci.swarm_pipeline.joint_support import _factor_groups, _scan
from oci.swarm_pipeline.phrase_factors import fit_sentence_factors


def _rows():
    # AB and CD are exactly independent. Each pair has a positive correlation
    # below the graph cutoff, so the two axes share the fallback PCA.
    def levels(pair, counts):
        return [
            s for s, n in zip(("", *pair, pair), counts, strict=True) for _ in range(n)
        ]

    ab = levels("ab", (4, 1, 5, 4))
    cd = levels("cd", (5, 1, 5, 3))
    train = [frozenset(x + y + t) for x, y, t in product(ab, cd, "ef")]
    query = list(map(frozenset, ("c", "d", "cd", "e", "ab", "")))
    return train, query


def test_unrelated_diffuse_topics_keep_missing_axis_ambiguous():
    train, query = _rows()
    a = np.array([1 if {"a", "b"} <= s else (i // 2) % 2 for i, s in enumerate(train)])
    for shift in (0, 1):
        order = np.roll(np.arange(len(train)), shift)
        z, zq, have, known = fit_sentence_factors(
            [train[i] for i in order], query, return_known=True, axis_known=True
        )
        # Each nonempty query mentions only one topic. A zero score alone is
        # not evidence of absence and must not set the membership rule.
        assert known.sum(1).tolist() == [1, 1, 1, 1, 1, 0]
        assert sorted(have.sum(0).tolist()) == [252, 280, 392]
        groups = _factor_groups(z, zq, have, known, min_group=12)
        for treatment in (a[order], 1 - a[order]):
            diag, warning = _scan(groups, [], treatment, len(query))
            assert diag["hard"] and diag["context_rows"] == 112
            assert diag["query_ambiguous"] == [True, True, True, True, False, True]
            assert warning.tolist() == [False, False, False, False, True, False]


def test_context_order_does_not_toggle_hard_absence_for_independent_topics():
    from types import SimpleNamespace

    from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
    from oci.swarm_pipeline.joint_support import joint_assignment_screen
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    train, query = _rows()
    a = np.array(
        [
            1
            if len(s & {"a", "b"}) == 1 or ("c" in s and not s & {"a", "b"})
            else (i // 2) % 2
            for i, s in enumerate(train)
        ]
    )

    def history(x):
        text = ". ".join("word" + v for v in sorted(x))
        return PatientHistory(notes=(PatientNote(-1.0, "note", text),))

    ordered = np.arange(len(train))
    for order in (
        ordered,
        np.roll(ordered, 1),
        np.random.default_rng(98).permutation(ordered),
    ):
        for treatment in (a[order], 1 - a[order]):
            study = SimpleNamespace(
                n_q=len(query),
                n_ctx=len(train),
                histories_ctx=tuple(history(train[i]) for i in order),
                histories_q=tuple(map(history, query)),
                X_manual_ctx=None,
                A_ctx=treatment,
                study_id="anonymous",
            )
            cache = MultimodalLongitudinalFeaturizerV2().prepare_cache(study)
            diag, warn = joint_assignment_screen(study, cache)
            assert not diag["lexical"]["hard"]
            assert diag["hard"] and diag["factors"]["context_rows"] == 168
            assert diag["factors"]["query_ambiguous"] == [
                True,
                True,
                True,
                True,
                False,
                True,
            ]
            assert not warn.any()
            assert diag["query_ambiguous"] == [True, True, True, True, False, True]
