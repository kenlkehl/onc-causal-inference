"""Read context-learned language counts. Exclude any responses or DGP labels."""

from pathlib import Path

import numpy as np

from .confirm_models import digest
from .raw_histories import split
from .reader_holdout import CONTEXT


def frequencies(
    i,
    *,
    group="develop",
    root=Path("lab/rich_arrays"),
    data=Path("lab/similarity"),
    tokenizer=Path("lab/raw_notes/tokenizer.json"),
):
    if group not in ("develop", "indirect"):
        raise ValueError("clinical development inputs only")
    key, rows = split(root, group)[i]
    path = data / group / (key + ".npz")
    with np.load(path, allow_pickle=False) as f:
        if (
            str(f["group"]) != group
            or str(f["sha"]) != digest(tokenizer)
            or int(f["n"]) != CONTEXT
        ):
            raise ValueError("mismatched counts or fitting partition")
        np.testing.assert_array_equal(rows, f["ids"])
        x = f["values"][:, :, 0].astype(np.float32)
    if not np.isfinite(x).all() or x.min() < 0.0 or x.shape[0] != len(rows):
        raise ValueError("invalid lexical counts")
    return key, rows, x, digest(path)
