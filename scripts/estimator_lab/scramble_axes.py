"""A coordinate intervention on an existing reader. All patient distances stay fixed."""

import argparse
from pathlib import Path

import numpy as np

from .confirm_models import digest
from .raw_histories import split
from .reader_features import save
from .reader_holdout import CONTEXT

SEEDS = (1178321, 8107991, 3148237)


def fixed_rotation(size, seed):
    if size < 1:
        raise ValueError("need positive width")
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(size, size)))
    result = q * np.sign(np.diag(r))
    if not np.allclose(result @ result.T, np.eye(size), atol=1.0e-11):
        raise ArithmeticError("not orthogonal")
    return result


def scramble(x):
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("expected complete patient features")
    return {
        f"view_rotate{j + 1}": x @ fixed_rotation(x.shape[1], seed)
        for j, seed in enumerate(SEEDS)
    }


def run(a):
    for key, rows in split(a.root, "develop"):
        file = a.home / "recorded/develop" / (key + ".npz")
        with np.load(file) as f:
            if str(f["group"]) != "develop" or not len(rows) > CONTEXT:
                raise ValueError("expected development histories")
            np.testing.assert_array_equal(f["rows"], rows)
            text = f["view_shared"].astype(float)
            assert text.shape == (len(rows), 80)
            np.testing.assert_array_equal(
                f["view_large"], np.column_stack((text, f["view_local"]))
            )
            result = scramble(text)
        save(
            a.out / "develop" / file.name,
            {"input": digest(file), "code": digest(Path(__file__)), "seeds": SEEDS},
            rows,
            "develop",
            result,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
