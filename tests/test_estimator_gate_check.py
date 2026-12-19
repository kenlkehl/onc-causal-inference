import numpy as np
from scipy.sparse import csr_matrix

from oci.estimator_lab.dialect import Dialect
from scripts.estimator_lab.example import examples
from scripts.estimator_lab.gate_check import losses


def test_randomized_check_matches_direct_square_loss():
    rng = np.random.default_rng(8)
    w = rng.dirichlet(np.ones(4), size=(3, 4))
    design = rng.normal(size=(3, 2, 19, 8))
    target = rng.normal(size=(3, 2, 19))
    gram = np.zeros((3, 2, 2, 8, 8))
    rhs = np.zeros((3, 2, 2, 8))
    for i in range(3):
        for c in range(2):
            x, y = design[i, c], target[i, c]
            gram[i, c, 0] = x.T @ x / len(y)
            gram[i, c, 1] = np.outer(x.mean(0), x.mean(0))
            rhs[i, c, 0] = x.T @ y / len(y)
            rhs[i, c, 1] = x.mean(0) * y.mean()

    def direct(v):
        f = np.einsum("bdni,bdi->bdn", design, v.reshape(3, 2, 8))
        err = f - target
        arm = err[:, 0, :] ** 2 + 0.25 * err[:, 1, :] ** 2
        return np.column_stack(
            [
                arm.mean(1),
                np.mean(err[:, 1, :] ** 2, 1),
                np.mean(err[:, 1, :], 1) ** 2,
                np.var(err[:, 1, :], axis=1),
            ]
        )

    other = w[:, :, ::-1]
    np.testing.assert_allclose(
        (losses(w, gram, rhs) - losses(other, gram, rhs))[:, :4],
        direct(w) - direct(other),
        atol=1.0e-12,
    )


def test_dialect_uses_only_fitted_context_for_new_statements():
    rng = np.random.default_rng(2398)
    z = rng.normal(size=(8, 4)).astype(np.float32)
    x = csr_matrix(rng.integers(0, 2, size=(256, 8)).astype(np.float32))
    cues = (np.zeros(4), np.array([0.5, 0.5, -0.5, -0.5]))
    model = Dialect.fit(x, z, np.ones(8), cues, width=3)
    a = model.transform(x[:1], z)
    empty = np.zeros((256, 2), dtype=np.float32)
    empty[1:, 0] = 1
    expanded = csr_matrix(np.column_stack([x.toarray(), empty]))
    all_values = model.transform(expanded, np.vstack([z, z[:2]]))
    assert 0 < a.shape[1] <= 3
    np.testing.assert_allclose(a[0], all_values[0], atol=1.0e-6)


def test_demonstration_keeps_response_and_truth_separate():
    c, q, check = examples(n=24)
    assert len(q) == len(check) == 16 and len(c) == 24
    assert all(set(u) == {"id", "notes"} for u in q)
    assert all(set(u) == {"id", "notes", "treatment", "y"} for u in c)
    assert round(np.mean([r["cate"] for r in check]), 4) == 0.04
