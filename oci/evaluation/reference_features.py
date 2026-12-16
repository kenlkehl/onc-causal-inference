"""Context-only inputs shared by the unsealed outcome comparators."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .cate_baselines import ContextPreprocessor


def feature_identity(clip: float) -> dict:
    from .sealed_featurizers import TextStreamFeaturizer

    return {
        "tabular": "raw",
        "multimodal": TextStreamFeaturizer().identity(),
        "preprocessor": {"class": "ContextPreprocessor", "clip": ContextPreprocessor().clip},
        "post_transform_clip": clip,
        "sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("reference_features.py", "cate_baselines.py", "sealed_featurizers.py")
        },
    }


def raw_matrices(inputs):
    if hasattr(inputs, "X_ctx"):
        return inputs.X_ctx, inputs.X_q
    from .sealed_featurizers import TextStreamFeaturizer

    x, q, _, _ = TextStreamFeaturizer().featurize(inputs)
    return x, q


def reference_matrices(x, q, clip: float):
    pre = ContextPreprocessor().fit(x)

    def transform(rows):
        # Standardized rare missing flags can be larger than any clinical value.
        return np.clip(np.asarray(pre.transform(rows), dtype=np.float64), -clip, clip)

    return transform(x), transform(q)
