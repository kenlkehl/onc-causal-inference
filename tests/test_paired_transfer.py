import numpy as np
import pytest

from scripts.estimator_lab import (
    paired_transfer as pair,
)
from scripts.estimator_lab import (
    paired_transfer_inputs as readers,
)


def fake_inputs():
    g = np.random.default_rng(552)
    n = 20
    words = g.normal(size=(n, 144))
    heads = {k: g.normal(size=(n, 128)) for k in readers.KEYS}
    paths = {"pfn": g.normal(size=(n, 80)), "text": g.normal(size=(n, 8))}
    text = np.column_stack((words, paths["pfn"]))
    both = np.column_stack((text, g.normal(size=(n, 64))))
    x = {
        "text_base": text,
        "both_base": both,
        "text_curve": np.column_stack((text, paths["text"])),
        "both_curve": np.column_stack((both, g.normal(size=(n, 16)))),
    }
    alt = {"text_raw": g.normal(size=(n, 8)), "both_raw": g.normal(size=(n, 16))}
    return x, paths, heads, alt


def test_same_features_outside_numeric_head():
    x, paths, heads, alt = fake_inputs()
    data = pair.combination(x, paths, heads, alt)
    z = data["amount"]
    assert z.shape == (20, 280)
    np.testing.assert_array_equal(z[:, :144], x["text_base"][:, :144])
    np.testing.assert_array_equal(z[:, 144:-8], heads["pfn"])
    np.testing.assert_array_equal(data["masked"][:, 144:-8], heads["masked"])
    for k in pair.PAIRS:
        np.testing.assert_array_equal(data[k][:, -8:], paths["text"])
    np.testing.assert_array_equal(data["both_distribution"][:, :-16], x["both_base"])
    alt["text_raw"][0, 0] = np.nan
    with pytest.raises(ValueError, match="coverage"):
        pair.combination(x, paths, heads, alt)


def test_missing_or_corrupt_export(tmp_path):
    _, _, heads, _ = fake_inputs()
    path = tmp_path / "scores.npz"
    rows = np.arange(20)
    np.savez(path, rows=rows, **heads)
    actual = readers.read(path, rows)
    np.testing.assert_array_equal(actual["masked"], heads["masked"])
    with pytest.raises(AssertionError):
        readers.read(path, rows[::-1])
    heads["pfn"][2, :] = np.nan
    np.savez(path, rows=rows, **heads)
    with pytest.raises(ValueError, match="invalid summaries"):
        readers.read(path, rows)


def test_panels_and_integrity(tmp_path):
    spec = {"supported": True, "setting": "table", "control": True}
    assert pair.expected(spec) == {
        "amount",
        "masked",
        "both_distribution",
        "text_distribution",
        "text_curve",
    }
    path = tmp_path / "case.json"
    values = {k: np.zeros((7, 2)) for k in pair.expected(spec)}
    pair.save(path, values, spec, 7)
    assert path.exists() and path.with_suffix(".npz").exists()
    spec["setting"] = "windows"
    with pytest.raises(ValueError, match="invalid forecasts"):
        pair.save(path, values, spec, 7)
    assert pair.expected(spec) == {"amount", "masked", "text_curve"}
    spec["supported"] = False
    assert not pair.expected(spec)


def test_replay_and_tampering():
    from dataclasses import replace
    from types import SimpleNamespace

    from oci.estimator_lab.study import Study
    from scripts.estimator_lab import metrics
    from scripts.estimator_lab.development import Example

    g = np.random.default_rng(712)
    x = g.normal(size=(15, 4))
    study = Study(x[:8], np.tile([0, 1], 4), np.arange(8), x[8:], "continuous")
    case = SimpleNamespace(target=g.normal(size=(7, 2)), unit=1.0)
    values = {k: g.normal(size=(7, 2)) for k in ("text_curve", "masked", "amount")}
    prior = []
    for origin, ix in [("internal", slice(None, 3)), ("external", slice(3, None))]:
        ref = Example(
            replace(study, query=study.query[ix]), case.target[ix], case.unit, {}
        )
        prior.extend(
            {
                "origin": origin,
                "method": k,
                **metrics.score(values["text_curve"][ix], ref),
            }
            for k in ("text_curve", "both_curve")
        )
    r, gap = pair.matched(prior, values, study, case, 3, True)
    assert len(r) == 8 and gap == 0.0
    values["text_curve"][2, 0] -= 1
    with pytest.raises(ValueError, match="replay differs"):
        pair.matched(prior, values, study, case, 3, True)
