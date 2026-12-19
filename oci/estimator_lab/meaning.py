"""Optional general-language prior for the presence or absence of a statement.

This small experiment supplies an inductive bias about English negation.
It has no examples of findings, diseases, treatments, patient labels or
study response mechanisms. A purely distributional comparator uses none
of these short prompts.
"""

import numpy as np


def anchors():
    nouns = (
        "signal",
        "feature",
        "finding",
        "change",
        "pattern",
        "condition",
        "trait",
        "marker",
        "characteristic",
        "difference",
        "result",
        "abnormality",
    )
    frames = [
        ("{x} present", "{x} absent"),
        ("positive for the {x}", "negative for the {x}"),
        ("there is a {x}", "there is no {x}"),
        ("evidence of the {x}", "no evidence of the {x}"),
        ("a {x} was detected", "a {x} was not detected"),
        ("the {x} is evident", "the {x} is not evident"),
        ("reports a {x}", "denies a {x}"),
        ("analysis confirms the {x}", "analysis excludes the {x}"),
        ("with the {x}", "without the {x}"),
        ("the {x} was observed", "the {x} was never observed"),
        ("the {x} is positive", "the {x} is negative"),
        ("the {x} was identified", "the {x} was not identified"),
        ("{x} seen", "{x} not seen"),
        ("a {x}", "no {x}"),
        ("the {x} was noted", "the {x} was not noted"),
        ("testing revealed a {x}", "testing did not reveal a {x}"),
        ("findings are consistent with a {x}", "findings are inconsistent with a {x}"),
    ]
    return [
        a.format(x=x).replace("a abnormality", "an abnormality")
        for x in nouns
        for f in frames
        for a in f
    ]


def polarity(vectors, alpha=0.08):
    """Fit a ridge classifier using only generic pairs of opposing statements."""
    if len(vectors) != len(anchors()) or not np.isfinite(vectors).all():
        raise ValueError("expected the complete list of language cues")
    center = vectors.mean(0)
    x = (vectors - center).astype(float)
    gram = x @ x.T
    gram.flat[:: len(gram) + 1] += alpha
    beta = x.T @ np.linalg.solve(gram, np.tile([1.0, -1.0], len(x) // 2))
    return center, beta
