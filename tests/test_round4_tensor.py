"""Synthetic checks for the optional centered MKL candidate in V3.5."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline import round3_components as kernels
from oci.swarm_pipeline import unified_v3 as pipeline
from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _factorial(groups=2, n=64):
    """Cross treatment, a binary structured factor and a categorical sentence."""
    i = np.arange(n)
    a = i % 2
    x = 2 * ((i // 2) % 2) - 1
    g = (i // 4) % groups
    ids = tuple((int(j),) for j in g)
    split = kernels.SentenceSetSplit(
        np.eye(groups), ids, ((),) * len(i), len(i), groups, True
    )
    return a, x, np.where(g == 0, 1, -1), split


def test_centering_recovers_product_without_duplicating_additive_text():
    _, x, t, sent = _factorial()

    def build(values, **kw):
        return kernels.build_mkl_tensor_feature_dicts(
            {"manual": values[:, None]}, [], sent, [], max_rank_tensor=1, **kw
        )[0]

    original = build(x)
    disabled = build(x, use_centered_tensor=False)
    centered = build(x, use_centered_tensor=True)
    scaled = build(8 * x - 32, use_centered_tensor=True)
    product = "mkl_manual_x_tall"
    for key in original:
        np.testing.assert_array_equal(original[key], disabled[key])
        if key != product:
            np.testing.assert_array_equal(original[key], centered[key])
        np.testing.assert_allclose(centered[key], scaled[key], atol=1e-12)
    # Compare Grams so a global eigenvector sign is immaterial.
    np.testing.assert_allclose(
        original[product] @ original[product].T, np.outer(t, t), atol=1e-12
    )
    np.testing.assert_allclose(
        centered[product] @ centered[product].T, np.outer(x * t, x * t), atol=1e-12
    )


def test_masked_product_matches_train_only_gram_and_rowwise_projection():
    rng = np.random.default_rng(739)
    tr, q = np.arange(20), np.arange(20, 26)
    x = rng.normal(size=(26, 3))
    vec = rng.normal(size=(26, 6))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    all_ids = tuple((i,) if i % 5 else () for i in range(26))
    novel = tuple(ids if i % 3 else () for i, ids in enumerate(all_ids))
    split = kernels.SentenceSetSplit(vec, all_ids, novel, len(vec), 6, True)

    def build(rows, query):
        return kernels.build_mkl_tensor_feature_dicts(
            {"manual": x[rows], "longitudinal_ts": x[rows, 1:]},
            [{"manual": x[query], "longitudinal_ts": x[query, 1:]}],
            split.slice_rows(rows),
            [split.slice_rows(query)],
            use_centered_tensor=True,
        )

    train, [ev], _, keys = build(tr, q)
    perm = rng.permutation(tr)
    tr_perm, [ev_perm], _, _ = build(perm, q)
    for key in keys:
        # Compare the fitted feature geometry, including eval-to-training rows.
        Z = np.vstack((train[key], ev[key]))
        Zp = np.vstack((tr_perm[key][np.argsort(perm)], ev_perm[key]))
        np.testing.assert_allclose(Z @ Z.T, Zp @ Zp.T, rtol=1e-7, atol=1e-7)

    for kind, ids in (("all", all_ids), ("nov", novel)):
        valid = np.array([bool(row) for row in ids])
        h, hq = valid[tr], valid[q]
        ts, [tq], _, _ = kernels.compute_set_rbf_gram_cross(
            split.slice_rows(tr), [split.slice_rows(q)], use_novel=(kind == "nov")
        )
        # The same train-only centering operator applies to BOTH factors and
        # to the resulting product. Mask rows outside this note population.
        H = np.diag(h.astype(float)) - np.outer(h, h) / h.sum()
        for name, x_block in (("manual", x), ("longitudinal_ts", x[:, 1:])):
            _, _, xs, [xq] = kernels._compute_structured_block_kernels(
                x_block[tr], [x_block[q]]
            )
            expected = H @ ((H @ xs @ H) * (H @ ts @ H)) @ H
            ex = (xq - xs[h].mean(axis=0)) @ H
            et = (tq - ts[h].mean(axis=0)) @ H
            eq = (ex * et - ((H @ xs @ H) * (H @ ts @ H))[h].mean(axis=0)) @ H
            eq[~hq] = 0.0
            key = f"mkl_{name}_x_t{kind}"
            Z = train[key]
            norm = h.sum() * Z.shape[1] / np.trace(expected)
            np.testing.assert_allclose(Z @ Z.T, expected * norm, atol=1e-9)
            np.testing.assert_allclose(ev[key] @ Z.T, eq * norm, atol=1e-9)
            np.testing.assert_array_equal(Z[~h], 0.0)
            np.testing.assert_array_equal(ev[key][~hq], 0.0)

    # Other rows, including unused sentence vectors in the training split's
    # vocabulary, must not affect training or a fixed query.
    x[q[2:]] *= -500
    vec[q[2:]] *= -1
    tr_single, [ev_single], _, _ = build(tr, q[1:2])
    for key in keys:
        np.testing.assert_array_equal(train[key], tr_single[key])
        np.testing.assert_allclose(ev[key][1:2], ev_single[key], atol=1e-12)


def _pooled(a, x, y, sent, rows, binary, *, centered=True, signed=None):
    bf = pipeline._BlockBundle({"manual": x[:, None]}, {"manual": ["x"]}, ("manual",))
    arms = pipeline._fit_pooled_s_outcome_candidates(
        bf.slice_rows(rows),
        bf,
        bf.slice_rows(np.arange(3)),
        a[rows],
        y[rows],
        rows // 8 % 2,
        is_binary=binary,
        is_refit=True,
        seed=18,
        use_centered_tensor=centered,
        use_mkl_signed_interactions=signed,
        sent_sub=sent.slice_rows(rows) if sent is not None else None,
        sent_va=sent,
        sent_q=sent.slice_rows(np.arange(3)) if sent is not None else None,
    )
    return np.stack([np.concatenate(arm["m_mkl_tensor_pool"]) for arm in arms])


@pytest.mark.parametrize("binary", [True, False])
def test_pooled_signed_block_selected_swap_and_affine_scale(binary, monkeypatch):
    a, x, t, sent = _factorial()
    rows = np.arange(len(a))
    y = (2 * a - 1) * x * t
    if binary:
        y = (y + 1.0) / 2.0
    selected = []
    original = pipeline._fit_joint_block_ridge

    def inspect_fit(bf, *args, **kwargs):
        fit = original(bf, *args, **kwargs)
        if "s_arm_mkl" in bf.block_order:
            selected.append(fit.lambdas[bf.block_order.index("s_arm_mkl")])
        return fit

    monkeypatch.setattr(pipeline, "_fit_joint_block_ridge", inspect_fit)
    pred = _pooled(a, x, y, sent, rows, binary)
    swapped = _pooled(1 - a, x, y, sent, rows, binary)
    assert len(selected) == 2 and np.all(np.isfinite(selected))
    np.testing.assert_allclose(pred, swapped[::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(pred[:, :3], pred[:, -3:], atol=1e-12)
    np.testing.assert_array_equal(np.sign(pred[1, : len(a)] - pred[0, : len(a)]), x * t)
    if not binary:
        affine = _pooled(a, x, 4 * y + 7, sent, rows, binary)
        np.testing.assert_allclose(affine, 4 * pred + 7, atol=1e-12)


def test_signed_cutoff_skips_partial_eigenspaces_and_no_text_is_unchanged():
    # Four balanced categories have three tied nonzero eigenvalues.
    a, x, t, sent = _factorial(groups=4)
    rows = np.arange(len(a))
    y = (2 * a - 1) * x * t
    perm = np.random.default_rng(91).permutation(rows)
    pred = _pooled(a, x, y, sent, rows, False)
    np.testing.assert_allclose(pred, _pooled(a, x, y, sent, perm, False), atol=1e-12)
    plain = _pooled(a, x, y, None, rows, False, centered=False)
    np.testing.assert_array_equal(plain, _pooled(a, x, y, None, rows, False))
    missing = kernels.SentenceSetSplit(
        np.zeros((0, 4)), ((),) * 64, ((),) * 64, 64, 4, True
    )
    np.testing.assert_array_equal(plain, _pooled(a, x, y, missing, rows, False))


def test_public_opt_in_reaches_nested_propensity_and_pooled_refits(monkeypatch):
    def encode(texts):
        return np.array(
            [[1.0, len(t), sum(map(ord, t)) % 7, ord(t[0]) % 5] for t in texts]
        )

    rng = np.random.default_rng(33)
    n = 96
    x = rng.normal(size=(n + 5, 3))
    a = rng.permutation(np.arange(n) % 2).astype(np.int8)
    hist = tuple(
        PatientHistory(notes=(PatientNote(-1.0, "note", f"item_{i % 9}"),))
        for i in range(n + 5)
    )
    study = FactualStudy(
        "sample",
        "continuous",
        "multimodal",
        a,
        rng.normal(size=n),
        5,
        x[:n],
        x[n:],
        histories_ctx=hist[:n],
        histories_q=hist[n:],
    )
    embedder = FrozenClinicalNoteEmbedder(
        model_name_or_path="custom_callable",
        encode_fn=encode,
        encode_fn_id="round4_test",
        use_global_cache=False,
    )
    assert not pipeline.UnifiedCausalPipelineV35().use_centered_tensor
    model = pipeline.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_numeric=False,
        note_embedder=embedder,
        use_centered_tensor=True,
        cf_trees=8,
    )
    original = pipeline.build_mkl_tensor_feature_dicts
    calls = {False: [], True: []}

    def capture(blocks, evs, sent, sent_evs, **kwargs):
        assert kwargs["use_centered_tensor"] is True
        result = original(blocks, evs, sent, sent_evs, **kwargs)
        assert "mkl_manual_x_tall" in result[0]
        pooled = kwargs.get("sentence_spectra_out") is not None
        calls[pooled].append((sent.n_rows, len(evs)))
        return result

    monkeypatch.setattr(pipeline, "build_mkl_tensor_feature_dicts", capture)
    result = model.fit_predict(study, seed=0)
    assert np.all(np.isfinite(result.cate))
    for sizes in calls.values():
        assert any(size <= 22 for size, _ in sizes)  # single inner fold
        assert any(40 <= size < 64 for size, _ in sizes)  # inner complement
        assert sizes.count((64, 2)) == 3  # full refits with validation and query


@pytest.mark.parametrize("binary", [False, True])
def test_retained_signed_tie_with_row_permutation(binary, monkeypatch):
    # Exactly balanced treatment x structured x three text groups.
    a, x, t, s = _factorial(groups=3, n=72)
    rows = np.arange(len(a))
    y = (2 * a - 1) * x * t
    if binary:
        y = (y + 1) / 2
    seen = []
    fit = pipeline._fit_joint_block_ridge

    def record(bf, *args, **kwargs):
        if "s_arm_mkl" in bf.block_order:
            seen.append(bf.blocks["s_arm_mkl"].shape[1])
        return fit(bf, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_fit_joint_block_ridge", record)
    pred = _pooled(a, x, y, s, rows, binary)
    shuffled = _pooled(a, x, y, s, np.random.default_rng(53).permutation(rows), binary)
    assert seen and min(seen) >= 2
    np.testing.assert_allclose(pred, shuffled, atol=1e-10, rtol=0)


def test_rank_cutoff_radial_clipping_and_mask():
    # A deliberately sparse projector has very large normalized coordinates.
    B = np.zeros((384, 2))
    B[:3] = np.array([[1.0, 1.0], [-1.0, 1.0], [0.0, -2.0]]) / np.sqrt([2.0, 6.0])
    K = B @ B.T
    h = np.ones(len(B), bool)
    h[-2:] = False
    q = 20 * K[:2]
    f, _ = kernels.spectral_features_from_centered_gram(K, [q], max_rank=1, has_tr=h)
    assert f.shape[1] == 0
    f, [g] = kernels.spectral_features_from_centered_gram(K, [q], max_rank=2, has_tr=h)
    np.testing.assert_allclose(np.linalg.norm(f[:3], axis=1), 8.0)
    np.testing.assert_allclose(np.linalg.norm(g, axis=1), 8.0)
    np.testing.assert_array_equal(f[~h], 0.0)
    perm = np.random.default_rng(56).permutation(len(K))
    z, [t] = kernels.spectral_features_from_centered_gram(
        K[np.ix_(perm, perm)], [q[:, perm]], max_rank=2, has_tr=h[perm]
    )
    np.testing.assert_allclose(g @ f[perm].T, t @ z.T, atol=1e-10)
    np.testing.assert_allclose(f[perm] @ f[perm].T, z @ z.T, atol=1e-10)


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("signed", [True, False])
def test_independent_options(center, signed, monkeypatch):
    kwargs = {"use_centered_tensor": center, "use_mkl_signed_interactions": signed}
    model = pipeline.UnifiedCausalPipelineV35(**kwargs)
    assert (model.use_centered_tensor, model.use_mkl_signed_interactions) == (
        center,
        signed,
    )
    assert (
        pipeline.UnifiedCausalPipelineV35(
            use_centered_tensor=center
        ).use_mkl_signed_interactions
        == center
    )
    a, x, t, s = _factorial()
    rows = np.arange(len(a))
    seen = []
    fit = pipeline._fit_joint_block_ridge

    def record(bf, *args, **kw):
        if "mkl_tset_all" in bf.block_order:
            seen.append("s_arm_mkl" in bf.block_order)
        return fit(bf, *args, **kw)

    monkeypatch.setattr(pipeline, "_fit_joint_block_ridge", record)
    pred = _pooled(
        a, x, (2 * a - 1) * x * t, s, rows, False, centered=center, signed=signed
    )
    assert seen == [signed]
    assert np.isfinite(pred).all()
