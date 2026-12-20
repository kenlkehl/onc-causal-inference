import numpy as np
import pytest
import torch
from torch.nn import functional as F

from oci.representation_lab import amount_identity as m
from scripts.estimator_lab import amount_fit


def test_boundaries_hold_ties_and_keep_unseen_values():
    values = np.repeat(np.arange(5), [4, 6, 40, 3, 2])
    grid = m.buckets(values)
    assert np.array_equal(grid, [0, 1, 2, 3])
    assert np.array_equal(
        np.searchsorted(grid, [-1, 1, 2, 2, 3, 6]), [0, 1, 2, 2, 3, 4]
    )
    with pytest.raises(ValueError):
        m.buckets(np.ones(100))


def test_dictionary_assignment_and_hellinger_geometry():
    x = F.normalize(
        torch.tensor([[1.0, 0.0], [0.9, 0.05], [0.0, 1.0], [0.08, 0.85]]), dim=1
    )
    z = torch.tensor([[5.0, 2.0], [10.0, 2.0], [3.0, 8.0], [6.0, 10.0]])
    c = m.coordinates(x, z)
    for key, h in c.items():
        torch.testing.assert_close(h.norm(dim=1), torch.ones(4))
        means = m.dictionary(h, 2, 11)
        a, _ = m.assignment(h, means)
        assert a[0] == a[1] and a[0] != a[2] and a[2] == a[3], key
    p = z.softmax(1)
    torch.testing.assert_close(
        c["density"][0] @ c["density"][1], (p[0] * p[1]).sqrt().sum()
    )
    torch.testing.assert_close(
        c["joint"] @ c["joint"].T, 0.5 * (x @ x.T + c["density"] @ c["density"].T)
    )


def test_mentions_by_patient():
    groups, locations = amount_fit.mentions(
        np.random.default_rng(2),
        np.array([0, 1, 1, 9, 11, 16]),
        np.array([1, 2, 1, 2, 0]),
        3,
    )
    assert list(groups) == [1, 1, 1, 1, 2, 2]
    assert list(locations[[0, -2, -1]]) == [0, 9, 10]


def test_infer_frozen_and_invariant_to_query_batch():
    x = np.random.default_rng(5).normal(size=(45, 384)).astype(np.float32)
    torch.manual_seed(7)
    net = m.Density(6, 8).eval()
    d = torch.as_tensor(x[:24])
    centers = {k: m.dictionary(v, 5, 18) for k, v in m.coordinates(d, net(d)).items()}
    net.train()
    pred = m.infer(net, centers, x, batch=9)
    assert not net.training
    for k, v in m.infer(net, centers, x[24:], batch=5).items():
        np.testing.assert_array_equal(pred[k][24:], v)
    with pytest.raises(ValueError):
        m.infer(net, {}, x)


def test_mapping_chosen_on_context_only_and_ambiguous_excluded():
    from oci.trajectory_learning.observations import Records
    from scripts.estimator_lab.amount_read import diagnostic

    r = Records.from_series(
        [
            {"A": [(-4, 3), (-2, 2)], "B": [(-5, 1)]},
            {"A": [(-6, 2), (-2, 4), (-2, 3)], "B": [(-3, 2)]},
        ]
    )
    flags = np.array([2, 2, 4, 2, 4, 6, 4])
    a = diagnostic(r, 1, flags, ("A",))
    assert (a["tested"], a["correct"], a["selected"], a["kept_correct"]) == (3, 2, 2, 1)
    assert a["occupied"] == 3 and a["mixed"] == 1
    # A singleton matching a type absent from the mapping set cannot be right.
    flags[2] = 1
    assert diagnostic(r, 1, flags, ("A",))["correct"] == 1


def test_full_path_scores_require_same_study():
    from scripts.estimator_lab import amount_assess, path_panel

    spec = {"frozen": "first", "cohort": "a", "study": "same", "supported": True}
    a = {
        "spec": spec,
        "details": {"cases": 1},
        "scores": dict.fromkeys(["means", *path_panel.VIEWS], 1),
    }
    b = {
        **a,
        "spec": dict(spec, frozen="second"),
        "scores": dict.fromkeys(amount_assess.VIEWS, 1),
    }
    both = amount_assess.verified(a, b, "first", "second")
    assert set(both) == {"means", *path_panel.VIEWS, *amount_assess.VIEWS}
    for bad in [
        dict(b, details={"cases": 2}),
        dict(b, scores={}),
        dict(b, spec=dict(b["spec"], study="different")),
    ]:
        with pytest.raises(ValueError):
            amount_assess.verified(a, bad, "first", "second")
