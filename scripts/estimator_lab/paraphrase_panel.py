"""Same patients and laws on versions of their observed text."""

from pathlib import Path

import numpy as np

from .history import DEVELOP
from .language_shift import SELECTED
from .novelty import studies


def rewritten(i, *, folder=Path("lab"), views=None, extras=None):
    key = SELECTED[i % len(SELECTED)]
    style = ("varied", "single", "new_site")[i // len(SELECTED)]
    if views is None:
        views = (
            "denoise64",
            "denoise64+local",
            "denoise64+semantic",
            "table+denoise64+semantic",
            "table+denoise64+local",
            "raw64+semantic",
        )

    def collect(source, rows):
        if key != source:
            raise ValueError("different cohort")
        cache = {}
        sources = {
            "rewritten": {"denoise64": "denoise64", "local": "local", "raw64": "raw64"},
            "meaning24": {"direction_24_34": "semantic"},
        }
        for name, mapping in (extras or {}).items():
            sources.setdefault(name, {}).update(mapping)
        for directory, mapping in sources.items():
            with np.load(folder / directory / key / (style + ".npz"), allow_pickle=False) as d:
                if not np.array_equal(d["rows"], rows):
                    raise ValueError("misaligned records")
                for column, feature in mapping.items():
                    if feature in cache:
                        raise ValueError("duplicate key")
                    cache[feature] = d[column]
        return cache

    for ex in studies(DEVELOP.index(key), views, inputs=collect):
        ex.labels["wording"] = style
        yield ex
