"""Clinical reader and artifact tests use a new, unnamed cue and fake weights."""

import numpy as np
import pytest
import torch

from oci.estimator_lab import adaptive
from oci.estimator_lab.api import Estimator
from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.opposition import Opposition
from oci.estimator_lab.orient import Orientation
from oci.estimator_lab.phrases import Background
from oci.estimator_lab.study import Study
from oci.estimator_lab.tokens import Vocabulary, tokenize
from scripts.estimator_lab.bundle import pack


def patient(t):
    return [{"day_from_index": -3, "text": t}]


def test_unmentioned_opposing_findings_shrink_to_the_context_mean():
    x = np.zeros((100, 2))
    x[:15, 0] = 1
    x[15:, 1] = 1
    y = Opposition.learn(np.array([4, 5]), x, np.ones(2), np.ones(2), width=1)
    assert y.paired[0]
    assert y.project(np.zeros((1, 2)))[0, 0] == 0.0
    out = y.project(x)
    assert np.mean(out) == pytest.approx(0.0, abs=1.0e-7)
    assert out[0] * out[-1] < 0


def build(tmp_path):
    torch.manual_seed(100)
    terms = np.unique(tokenize(patient("Signal detected. Signal absent."))[0][0])
    vocab = Vocabulary(terms, np.array([], np.int32), 0)
    h = LexicalEncoder(vocab, 4, 8).eval()
    h.save(tmp_path / "encoder.pt")
    t = Orientation(np.zeros(4), np.eye(4))
    t.save(tmp_path / "proj.npz")
    n = 120
    a = np.arange(n) % 2
    s = Study(np.ones((n, 1)), a, a, np.ones((3, 1)), "binary")
    p = len(adaptive.candidates(s).features)
    w = len(adaptive.NAMES)
    np.savez(
        tmp_path / "fake.npz",
        format="arm_mixer_v2",
        names=np.asarray(adaptive.NAMES),
        center=np.zeros(p),
        sd=np.ones(p),
        count=1,
        layers0=1,
        W0_0=np.zeros((p, 4 * w)),
        b0_0=np.zeros(4 * w),
    )
    bg = Background.learn([patient("previously unrelated terms")] * 25)
    bg.save(tmp_path / "ref.npz")
    return pack(
        tmp_path / "saved",
        tmp_path / "fake.npz",
        [tmp_path / "encoder.pt"],
        tmp_path / "proj.npz",
        tmp_path / "ref.npz",
        3,
        visit_groups=2,
    )


def test_optional_unsupervised_factors_raw_notes(tmp_path):
    from oci.estimator_lab.incidence import WordFactors
    from scripts.estimator_lab.hints import histories

    n = 512
    source = histories(40001, n, 0.74, q=8, themes=4, clues=10, width=96)
    reader = build(tmp_path)
    experimental = reader.with_word_factors(method="frequency")
    c, q = source.notes[:n], source.notes[n:]
    c[0] = None
    q[1] = []
    a, b, info = experimental.reader.read(c, q)
    a0, b0, base = reader.reader.read(c, q)
    d = info["factor_columns"]
    assert d >= 2 and base["factor_columns"] == 0
    extra = reader.with_word_factors()
    ca, cu, meta = extra.reader.read(c, q)
    assert meta["factor_columns"] > 0 and np.isnan(cu[1]).all()
    np.testing.assert_allclose(extra.reader.read(c, q[:1])[1], cu[:1], atol=1.0e-6)
    enhanced = reader.with_word_factors(method="enriched")
    ca, cu, meta = enhanced.reader.read(c, q)
    k = meta["factor_columns"]
    assert k > 0
    np.testing.assert_allclose(ca[:, :-k], a0)
    np.testing.assert_allclose(cu[:, :-k], b0)
    assert np.isnan(ca[0]).all() and np.isnan(cu[1]).all()
    np.testing.assert_allclose(enhanced.reader.read(c, q[:1])[1], cu[:1], atol=1.0e-6)
    assert np.isnan(enhanced.reader.read(c, [None])[1]).all()
    expected = WordFactors.fit(c, method="categorical")
    np.testing.assert_allclose(a[:, -d:], expected.transform(c))
    np.testing.assert_allclose(b[:, -d:], expected.transform(q))
    np.testing.assert_allclose(a[:, :-d], a0)
    np.testing.assert_allclose(b[:, :-d], b0)
    assert np.isnan(a[0]).all() and np.isnan(b[1]).all()
    once = experimental.reader.read(c, q[:1])
    np.testing.assert_allclose(once[1][0], b[0], atol=1.0e-6)
    assert WordFactors.fit([patient("No change.")] * 64, allow_empty=True) is None
    table = Estimator.load(tmp_path / "saved", with_text=False)
    with pytest.raises(ValueError, match="text encoder"):
        table.with_word_factors()


def test_raw_inference_no_hidden_labels(tmp_path):
    reader = build(tmp_path)
    records = [patient("Signal detected." if i % 3 == 0 else "Signal absent.") for i in range(150)]
    records[8] = None
    q = [patient("Signal absent."), patient("Signal detected."), []]
    a = np.arange(len(records)) % 2
    inputs = {
        "treatment": a,
        "y": (a + np.arange(len(records)) // 2) % 2,
        "endpoint": "binary",
        "notes": records,
        "query_notes": q,
    }
    result = reader.predict(**inputs, diagnostics=True)
    assert (
        result["local_columns"] > 0
        and result["timing_columns"] == 12
        and result["missing_histories"] == result["missing_query_histories"] == 1
    )
    assert result["cate"].shape == (len(q),)
    one = reader.predict(**{**inputs, "query_notes": q[:1]})
    np.testing.assert_allclose(one["cate"], result["cate"][:1], atol=1.0e-6)
    s, _ = reader.study(**inputs, x=np.ones((len(a), 3)), query_x=np.ones((len(q), 3)), embedded=2)
    np.testing.assert_array_equal(s.x[:, -2:], np.ones((len(a), 2)))
    assert s.embedded == 2
    with pytest.raises(ValueError, match="pretreatment"):
        reader.predict(**{**inputs, "query_notes": [[{"text": "later", "day_from_index": 5}]]})
    with pytest.raises(ValueError, match="sources differ"):
        reader.predict(**inputs, x=np.ones((len(a), 1)))
    with pytest.raises(TypeError):
        reader.predict(**inputs, true_cate=np.ones(len(q)))
    table = Estimator.load(tmp_path / "saved", with_text=False)
    assert table.reader is None
    with pytest.raises(ValueError, match="no text encoder"):
        table.predict(**inputs)
    (tmp_path / "saved" / "directions.npz").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="damaged"):
        Estimator.load(tmp_path / "saved")


def test_optional_report_factors_context_only(tmp_path):
    from oci.estimator_lab.phrase_groups import PhraseGroups
    from scripts.estimator_lab.oblique import simulate

    records = simulate(2, 860, 6, style=0.77)
    base = build(tmp_path)
    probe = base.with_report_factors()
    c, q = records.context, records.usual
    a, b, meta = probe.reader.read(c, q)
    d = meta["factor_columns"]
    assert 1 <= d <= 32
    expected = PhraseGroups.fit(c, restrict=True)
    np.testing.assert_allclose(a[:, -d:], expected.transform(c))
    np.testing.assert_allclose(b[:, -d:], expected.transform(q))
    # Out-of-sample language never changes the vocabulary or weights.
    aa, bb, _ = probe.reader.read(c, [q[0], None, records.changed[2]])
    np.testing.assert_allclose(aa, a)
    np.testing.assert_allclose(bb[0], b[0], atol=1.0e-6)
    assert np.isnan(bb[1]).all()
    with pytest.raises(ValueError, match="either word or report"):
        probe.with_word_factors()
    with pytest.raises(ValueError, match="either word or report"):
        base.with_word_factors().with_report_factors()
    with pytest.raises(ValueError, match="checkpoint"):
        base.with_report_factors(tmp_path / "missing")


def test_full_order_average_preserves_predictand_and_ignores_input_order(tmp_path):
    model = build(tmp_path)
    rng = np.random.default_rng(981763)
    n = 124
    x = rng.normal(size=(n, 6))
    q = rng.normal(size=(10, 6))
    ids = [f"patient-{j}" for j in range(n)]
    y = rng.binomial(1, 0.47, n)
    a = rng.binomial(1, 0.48, n)

    def fit(ix, k, z, repeats=3):
        return model.predict(
            treatment=a[ix],
            y=y[ix],
            x=x[ix][:, k],
            query_x=z[:, k],
            endpoint="binary",
            order_repeats=repeats,
            context_ids=[ids[j] for j in ix],
            diagnostics=True,
        )

    standard = fit(np.arange(n), np.arange(6), q)
    reverse = fit(rng.permutation(n), rng.permutation(6), q)
    one = fit(rng.permutation(n), rng.permutation(6), q[:1])
    assert standard["tied_context_columns"] == 0 and standard["order_repeats"] == 3
    assert standard["order_cate_max_sd"] >= standard["order_cate_rms_sd"] >= 0
    np.testing.assert_allclose(
        np.mean(standard["order_cate_sd"] ** 2), standard["order_cate_rms_sd"] ** 2
    )
    np.testing.assert_allclose(np.max(standard["order_cate_sd"]), standard["order_cate_max_sd"])
    assert (standard["order_cate_min"] <= standard["cate"] + 1.0e-9).all()
    assert (standard["order_cate_max"] >= standard["cate"] - 1.0e-9).all()
    for key in (
        "mu0",
        "mu1",
        "cate",
        "order_mu0_sd",
        "order_mu1_sd",
        "order_cate_sd",
        "order_cate_min",
        "order_cate_max",
    ):
        np.testing.assert_allclose(standard[key], reverse[key], rtol=1.0e-10, atol=1.0e-10)
        np.testing.assert_allclose(one[key], standard[key][:1], atol=1.0e-8)
    np.testing.assert_allclose(standard["mu1"] - standard["mu0"], standard["cate"])
    np.testing.assert_allclose(standard["ate"], standard["cate"].mean())
    with pytest.raises(ValueError, match="2 to"):
        fit(np.arange(n), np.arange(6), q, 1)


def test_horizon_support(tmp_path):
    reader = build(tmp_path)
    a = np.arange(30) % 2
    with pytest.raises(ValueError, match="horizon"):
        reader.predict(
            x=a[:, None],
            query_x=[[1]],
            treatment=a,
            y=np.ones(30),
            endpoint="rmst",
            event=np.zeros(30),
            horizon=730,
        )


def test_more_local_vocabulary_is_learned_without_outcomes(tmp_path):
    build(tmp_path)
    default = Estimator.load(tmp_path / "saved")
    variant = default.with_local_vocabulary()
    context = [
        patient(f"Signal {a}. Other {b}. Hx {c}.")
        for a in ("detected", "absent")
        for b in ("never", "frequent")
        for c in ("pending", "available")
        for _ in range(24)
    ]
    query = [
        patient("Signal detected. Other frequent. Hx available."),
        patient("Unknown writer. A new vocabulary."),
        None,
    ]
    x, y, info = variant.reader.read(context, query)
    x0, y0, _ = default.reader.read(context, query)
    n = info["factor_columns"]
    assert 0 < n <= 64
    np.testing.assert_allclose(x[:, :-n], x0)
    np.testing.assert_allclose(y[:, :-n], y0)
    assert np.isfinite(y[:-1]).all() and np.isnan(y[-1]).all()
    one = variant.reader.read(context, query[:1])
    np.testing.assert_allclose(one[0], x)
    np.testing.assert_allclose(one[1], y[:1], atol=2e-5)
    missing = variant.reader.read(context, [None])
    assert np.isnan(missing[1]).all()
    assert variant.reader.read(context[:100], query)[2]["factor_columns"] == 0
    with pytest.raises(ValueError, match="encoder"):
        Estimator.load(tmp_path / "saved", with_text=False).with_local_vocabulary()


def test_unknown_temporal_measurement_and_missing_reports(tmp_path):
    build(tmp_path)

    def notes(i):
        return [
            {"day_from_index": t - 6, "text": f"The marker lurvix was {i + t * (i % 5)} today."}
            for t in range(6)
        ]

    histories = [notes(i) for i in range(125)]
    model = Estimator.load(tmp_path / "saved").with_quantities()
    x, y, d = model.reader.read(histories[:120], [*histories[-2:], None])
    k = d["numeric_columns"]
    assert k >= 1 and np.isnan(y[-1]).all()
    assert np.isfinite(x[:, -k:]).any()
    left, one, _ = model.reader.read(histories[:120], [histories[-1]])
    np.testing.assert_allclose(x, left)
    np.testing.assert_allclose(one, y[1:2])
    with pytest.raises(ValueError, match="reader"):
        Estimator.load(tmp_path / "saved", with_text=False).with_quantities()
