"""Exactly the same development studies with weighted unsupervised features."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .clean_panel import studies as original
from .history import DEVELOP
from .mixed_inputs import N
from .mixed_panel import studies as mixed


def studies(i, root=Path("lab"), method="weighted"):
    name = DEVELOP[i] + ".npz"
    with np.load(root / method / name) as terms:
        for version, folder, experiments, base, features in (
            ("mixed", "mixed_words", mixed(i), "default", "combined"),
            (
                "ordinary",
                "clean",
                original(i, views=("large+pairs+visits",)),
                "large+pairs+visits",
                "ordinary",
            ),
        ):
            with np.load(root / folder / name) as f:
                if not np.array_equal(terms["rows"], f["rows"]):
                    raise ValueError("patients changed")
            x = terms[features]
            for ex in experiments:
                if ex.labels["view"] != base:
                    continue
                study = replace(
                    ex.study,
                    x=np.column_stack([ex.study.x, x[:N]]),
                    query=np.column_stack([ex.study.query, x[N:]]),
                )
                info = dict(ex.labels, view=method, version=version, p=study.x.shape[1])
                yield replace(ex, study=study, labels=info)
