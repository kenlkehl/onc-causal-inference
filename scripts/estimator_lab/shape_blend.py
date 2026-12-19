"""Separate a predictor's population mean from its pattern of differences.

All alignment takes place on a fixed subset of context patients. The
estimate for a new patient is independent of who else needs predictions.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import working_response
from oci.representation_lab import common_product, followup, product_spaces, space_fit

from . import align_means
from .confirm_models import digest

NAMES = ("groups", "groups_half", "groups_shifted", "groups_shifted_half")


def protocol(device):
    if device not in ("cpu", "cuda"):
        raise ValueError("expected CPU or CUDA for candidate search")
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (common_product, followup, product_spaces, space_fit, align_means)
        ),
    ]
    return {
        "device": device,
        "methods": list(NAMES),
        "primary": "groups_shifted_half",
        "rmst": "calibrated",
        "control": "hybrid",
        "anchors": 512,
        "code": {p.name: digest(p) for p in files},
    }


def blend(hybrid, curved, count, *, upper):
    """For each method the first count rows contain the fitted study anchors."""
    if (
        hybrid.ndim != 2
        or hybrid.shape[1] != 2
        or not 0 < count < len(hybrid)
        or hybrid.shape != curved.shape
        or not np.isfinite(hybrid).all()
        or not np.isfinite(curved).all()
        or (
            upper is not None
            and (
                min(hybrid.min(), curved.min()) < 0.0
                or max(hybrid.max(), curved.max()) > upper
            )
        )
    ):
        raise ValueError("invalid reference, alternative or anchors")
    target = hybrid[:count].mean(axis=0)
    shift = align_means.location(curved[:count], target, upper)
    adjusted = curved + shift
    if upper is not None:
        adjusted = adjusted.clip(0.0, upper)
    if not np.allclose(target, adjusted[:count].mean(0), atol=1e-10, rtol=1e-9):
        raise ArithmeticError("arm means changed")
    return dict(
        zip(
            NAMES,
            (curved, (hybrid + curved) / 2.0, adjusted, (hybrid + adjusted) / 2.0),
            strict=True,
        )
    )


def curved(study, device):
    """Treatment support, observation process and product basis from the study."""
    if study.outcome == "rmst":
        response, _ = followup.signals(study)
        y = response["calibrated"].signal
    else:
        y, _ = working_response(study)
    groups = product_spaces.library(study, y, device=device, keep=12)
    if groups:
        value = space_fit.regress(groups, study.a, y, wide=True)
    else:
        level = [y[study.a == j].mean() for j in (0, 1)]
        value = np.tile(level, (len(study.query), 1))
    if study.outcome != "continuous":
        value = value.clip(0.0, 1.0)
    return value * study.unit


def predict(study, bank, model, reference, *, device="cpu"):
    """Use the context anchors already chosen by the v2 treatment estimator."""
    n = min(study.n, 512)
    if (
        str(model["format"]) != "arm_mixer_v2"
        or len(bank.anchors) != n
        or reference.shape != (len(study.query), 2)
    ):
        raise ValueError("requires the matched hybrid and its context anchor set")
    ids = np.linspace(0, study.n - 1, n, dtype=int)
    w = network.channel_weights(bank.features, model)
    y = network.combine(study, replace(bank, output=bank.anchors), w)
    ext = replace(study, query=np.vstack((study.x[ids], study.query)))
    groups = curved(ext, device)
    upper = None if study.outcome == "continuous" else study.unit
    values = blend(np.vstack((y, reference)), groups, n, upper=upper)
    return {key: v[n:] for key, v in values.items()}
