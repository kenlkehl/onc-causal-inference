"""Separate convolution precision from changes in other note measurements.

Only development simulations are replayed. This code takes complete
pretreatment token arrays before observing the simulated responses.
"""

import numpy as np
import torch

from oci.note_learning import inference
from oci.note_learning.full_text import SequenceStore
from oci.note_learning.records import Histories

from .confirm_models import digest
from .history import DEVELOP
from .transport_features import NAMES


def summary(arrays):
    expected = {"archive", "replay", "historical", "single", "low"}
    if set(arrays) != expected:
        raise ValueError("missing precision control")
    shape = arrays["archive"].shape
    if (
        len(shape) != 2
        or shape[1] != 80
        or any(x.shape != shape or not np.isfinite(x).all() for x in arrays.values())
    ):
        raise ValueError("need matched feature matrices")
    out = []
    for left, right in [
        ("archive", "historical"),
        ("archive", "low"),
        ("archive", "single"),
        ("archive", "replay"),
        ("low", "single"),
        ("single", "replay"),
    ]:
        change = arrays[left].astype(float) - arrays[right]
        out.append(
            {
                "first": left,
                "second": right,
                "rms": float(np.sqrt(np.mean(change**2))),
                "largest": float(abs(change).max()),
            }
        )
    return out


def variants(archive, replay):
    """Change only the shared 80 coordinates under the old and new conditions."""
    if (
        archive.shape != replay.shape
        or archive.ndim != 2
        or archive.shape[1] != 288
        or not np.array_equal(np.isnan(archive), np.isnan(replay))
    ):
        raise ValueError("unmatched precision control")
    return {
        "archive": archive,
        "runtime": replay,
        "shared": np.column_stack([replay[:, :80], archive[:, 80:]]),
        "others": np.column_stack([archive[:, :80], replay[:, 80:]]),
    }


@torch.inference_mode()
def verify(a, rows, archive, runtime):
    """Run a controlled pair from the original encoded text."""
    model = a.models / NAMES["large"]
    reader = inference.load(model, device=a.device).reader
    source = DEVELOP[a.index]
    key = digest(model / "sequence.pt")
    with np.load(a.precision / (source + ".npz"), allow_pickle=False) as f:
        if (
            str(f["model"]) != key
            or not bool(f["bf16"])
            or str(f["group"]) != "develop"
        ):
            raise ValueError("expected the original BF16 development measurements")
        np.testing.assert_array_equal(f["rows"], rows)
        large = reader.basis.transform(f["learned_sequence"])
    docs, original = Histories.load(
        a.documents / source, digest(model / "tokenizer.json"), "develop"
    )
    order = np.argsort(original)
    ix = order[np.searchsorted(original[order], rows)]
    np.testing.assert_array_equal(original[ix], rows)
    store = SequenceStore(
        docs, reader.sequence.config.vocab, device=a.device, cache=False
    )
    arrays = {
        "archive": archive[:, :80],
        "replay": runtime[:, :80],
        "historical": large,
    }
    for name, bf16 in (("single", False), ("low", True)):
        v = reader.sequence.predict(store, rows=ix, patients=48, limit=4096, bf16=bf16)
        arrays[name] = reader.basis.transform(v)
        print("convolution", name, flush=True)
    return summary(arrays)
