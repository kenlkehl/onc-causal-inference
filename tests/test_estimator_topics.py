"""All document labels must be learned without using query content."""

import numpy as np
import pytest

from oci.estimator_lab.visit_topics import VisitTopics


def test_learnt_topics_and_future_mask():
    terms = (
        "visit summary routine scheduled review",
        "urgent question message request",
        "investigation imaging report findings",
    )

    def story(days, order):
        return [{"day_from_index": d, "text": terms[k]} for d, k in zip(days, order, strict=True)]

    records = [story([-14, -10, -8, -1], [0, j % 3, 1, 2]) for j in range(40)]
    q = story([-10, -1], [2, 2])
    fitted, context = VisitTopics.fit(records, k=3, width=64)
    assert len(fitted.axes) == 3
    new = fitted.transform([q, records[0], None])
    np.testing.assert_allclose(new[0], fitted.transform([q])[0])
    np.testing.assert_allclose(new[1], context[0])
    assert np.isnan(new[2]).all()
    assert (new[0, 4::4] > 0.0).sum() == 1
    earlier = fitted.transform([story([-10, -6], [2, 2])])[0]
    assert new[0, 1] > earlier[1] and new[0, 3] < earlier[3]
    with pytest.raises(ValueError):
        fitted.transform([story([1], [2])])
    with pytest.raises(ValueError):
        VisitTopics.fit([None, None])
