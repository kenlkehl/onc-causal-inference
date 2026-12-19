"""Optional general-language prior for the presence or absence of a statement.

This small experiment supplies an inductive bias about English negation.
It has no examples of findings, diseases, treatments, patient labels or
study response mechanisms. A purely distributional comparator uses none
of these short prompts.
"""

import numpy as np


def anchors(*, expanded=False):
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
    if expanded:
        nouns = nouns + ("problem", "event", "symptom", "sign", "disturbance", "complaint")
        frames.extend(
            [
                ("the report shows a {x}", "the report shows no {x}"),
                ("a clear {x} was detected", "no {x} was detected"),
                ("a {x} is apparent", "a {x} is not apparent"),
                ("a {x} is reported", "a {x} is denied"),
                ("a {x} is documented", "no {x} is documented"),
                ("a {x} is confirmed", "a {x} is ruled out"),
                ("confirmation of the {x}", "absence of the {x}"),
                ("a {x} is described", "a {x} is not described"),
                ("a {x} was seen", "no {x} was seen"),
                ("there are signs of a {x}", "there is no sign of a {x}"),
                ("we did identify a {x}", "we did not identify a {x}"),
                ("shows a {x}", "does not show a {x}"),
                ("a {x} is noted", "there is no indication of a {x}"),
                ("with a {x}", "free of any {x}"),
                ("a {x} was found", "no {x} was found"),
                ("we found a {x}", "we found no {x}"),
                ("on exam a {x} was identified", "on exam no {x} was identified"),
                ("the test shows a {x}", "testing found no {x}"),
                ("{x} positive", "{x} negative"),
                ("evidence for the {x}", "no evidence for the {x}"),
                ("a {x} exists", "no {x} exists"),
                ("we detect a {x}", "we detect no {x}"),
                ("{x} is present", "{x} not present"),
                ("{x} identified", "{x} not identified"),
                ("known {x}", "no known {x}"),
                ("some evidence of a {x}", "no clear evidence of a {x}"),
                ("there was a {x} on testing", "testing was negative for any {x}"),
                ("the {x} is seen", "the {x} is absent"),
            ]
        )
    return [
        a.format(x=x).replace("a abnormality", "an abnormality").replace("a event", "an event")
        for x in nouns
        for f in frames
        for a in f
    ]


def polarity(vectors, alpha=0.08, *, expanded=False):
    """Fit a ridge classifier using only generic pairs of opposing statements."""
    if len(vectors) != len(anchors(expanded=expanded)) or not np.isfinite(vectors).all():
        raise ValueError("expected the complete list of language cues")
    center = vectors.mean(0)
    x = (vectors - center).astype(float)
    gram = x @ x.T
    gram.flat[:: len(gram) + 1] += alpha
    beta = x.T @ np.linalg.solve(gram, np.tile([1.0, -1.0], len(x) // 2))
    return center, beta
