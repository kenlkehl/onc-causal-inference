import numpy as np
import pytest
import torch

from oci.trajectory_learning import encoder
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale, Store
from scripts.estimator_lab.series_fit import partitions


def toy(q=49.0):
    return Records.from_series(
        [
            {"a": [(-3, 2.0), (-1, 1.0)], "b": [(-200, 0.1)]},
            {"a": [(-1, 7.0), (-2, 8.0)], "b": [(-2, -0.1)]},
            None,
            {"unseen": [(0, 999)], "a": [(-q, q)]},
        ]
    )


def test_norms_use_training_people_and_retain_recorded_times():
    mask = np.array([1, 1, 1, 0], bool)
    s = Scale.fit([toy()], [mask], min_people=2)
    assert s == Scale.fit([toy(2000)], [mask], min_people=2)
    assert s.keys == ("a", "b")
    assert s.mean == (4.5, 0.0)
    row, channel, values = s.prepare(toy())
    np.testing.assert_array_equal(row, [0, 0, 0, 1, 1, 1, 3])
    np.testing.assert_array_equal(channel, [0, 0, 1, 0, 0, 1, 0])
    assert values.shape == (7, 3) and values[2, 1] > values[0, 1] > values[1, 1]
    with pytest.raises(ValueError):
        Records.from_series([{"a": [(1, 3)]}])
    with pytest.raises(ValueError):
        Records.from_series([{"a": [(-1, np.inf)]}])


def test_pack_alignment_and_no_query_influence(tmp_path):
    x = toy()
    scale = Scale.fit([x], [np.array([1, 1, 1, 0], bool)], min_people=2)
    ids = np.arange(x.n)
    x.save(tmp_path / "r.npz", ids, "example")
    data = Records.load(tmp_path / "r.npz", ids, "example")
    with pytest.raises(AssertionError):
        Records.load(tmp_path / "r.npz", ids[::-1])
    with pytest.raises(ValueError):
        Records.load(tmp_path / "r.npz", ids, "old")
    store = Store([data, toy(999.0)], scale, "cpu")
    net = encoder.Encoder(encoder.Config(2, 7, width=12)).eval()
    empty = Store([Records.from_series([{}, None, {"unknown": [(0, 99)]}])], scale, "cpu")
    assert np.all(encoder.read(net, empty, output="local") == 0)
    v = encoder.read(net, store, batch_size=1, output="local")
    u = encoder.read(net, store, batch_size=6, output="local")
    np.testing.assert_allclose(v, u, atol=1.0e-6)
    assert np.all(v[2] == 0)
    np.testing.assert_allclose(v[:3], v[4:7], atol=1.0e-6)
    ix = [7, 2, 5, 3, 4, 0, 1, 6]
    np.testing.assert_allclose(net.local(store.batch(ix)).detach().numpy(), v[ix], atol=1.0e-6)
    out = encoder.read(net, store)
    typ = tmp_path / "best.pt"
    encoder.save(net, scale, {"source": "abc"}, typ)
    restored, rr, info = encoder.load(typ)
    assert rr == scale and info == {"source": "abc"}
    np.testing.assert_allclose(encoder.read(restored, store), out)
    net.train()
    loss = net(store.batch(ix)).square().mean()
    loss.backward()
    for p in net.parameters():
        assert p.grad.isfinite().all() and p.grad.norm() > 0


def test_time_order_and_key_order():
    obs = toy()
    scale = Scale.fit([obs], [np.ones(obs.n, bool)], min_people=2)
    torch.manual_seed(883)
    net = encoder.Encoder(encoder.Config(2, 3)).eval()
    a = {"b": [(-2, 0.0)], "a": [(-3, 2.0), (-5, 3.0)]}
    b = {"a": [(-5, 3.0), (-3, 2.0)], "b": [(-2, 0.0)]}
    c = {"b": [(-2, 0.0)], "a": [(-3, 3.0), (-5, 2.0)]}
    x = Records.from_series([a, b, c])
    v = encoder.read(net, Store([x], scale, "cpu"))
    np.testing.assert_allclose(v[0], v[1], atol=1.0e-6)
    assert np.linalg.norm(v[2] - v[0]) > 1.0e-5


def test_cohort_split():
    groups = [("one", np.arange(500)), ("two", np.arange(600, 900))]
    ids, site, r, tr, va = partitions(groups)
    assert len(r) == 40 and len(va) == 80 and len(tr) == 680
    assert len(np.unique(ids[np.r_[r, tr, va]])) == 800
    assert np.array_equal(site == 0, ids < 500)
    with pytest.raises(ValueError):
        partitions(groups + groups)


def test_parquet_structural_extraction():
    pa = pytest.importorskip("pyarrow")
    from scripts.estimator_lab.series_inputs import pack

    obs = pa.Table.from_pylist(
        [
            {
                "labs": [],
                "vitals": [{"day_from_index": -8, "v": 4.0}],
                "pros": [],
                "encounters": [],
            },
            {
                "labs": [
                    {
                        "day_from_index": -4,
                        "results": [{"component": "x", "value": 5.0, "unit": "mg"}],
                    }
                ],
                "vitals": [],
                "pros": [
                    {
                        "day_from_index": -11,
                        "instrument": "s",
                        "recall_days": 2,
                        "responses": [{"symptom": "y", "attribute": "z", "score": 7}],
                    }
                ],
                "encounters": [
                    {"day_from_index": -9, "setting": "s", "icd10cm": ["9B"], "cpt": ["12", "34"]}
                ],
            },
        ]
    )
    keys = {}
    parts = []
    pack(obs, keys, parts, np.array([11, 2]))
    names = list(keys)
    values = {names[j]: (r, d, x) for part in parts for r, j, d, x in zip(*part, strict=True)}
    assert values["lab|x|mg"] == (2, -4, 5.0)
    assert values["vital|v"] == (11, -8, 4.0)
    assert values["pro|s|2|y|z"] == (2, -11, 7.0)
    assert (
        values["setting|s"]
        == values["cpt|12"]
        == values["cpt|34"]
        == values["icd10cm|9B"]
        == (2, -9, 1.0)
    )
