"""Predict on a factual Study. No outcome generators or scoring targets."""

import hashlib
from pathlib import Path

import numpy as np

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.api import Estimator


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class StudyEstimator:
    """Compare the chosen mixture with a common response and a constant effect."""

    def __init__(self, bundle, alternative=None):
        self.model = Estimator.load(bundle, with_text=False).model
        self.alternative = network.load(alternative) if alternative else None
        for item in [self.model, self.alternative]:
            if item is not None and (
                str(item["format"]) != "arm_mixer_v2" or tuple(item["names"]) != adaptive.NAMES
            ):
                raise ValueError("incompatible study model")

    def __call__(self, study):
        b = adaptive.candidates(study)
        if not all(b.support):
            return {}

        def estimate(m):
            return network.combine(study, b, network.channel_weights(b.features, m))

        out = {"selected": estimate(self.model)}
        if self.alternative is not None:
            out["unrestricted"] = estimate(self.alternative)
        for method in ("common", "unadjusted", "conservative", "orthogonal"):
            out[method] = b.output[:, :, adaptive.NAMES.index(method)]
        return out


class Previous:
    def __init__(self, path):
        self.model = network.load(path)
        if str(self.model["format"]) != "arm_mixer_v1":
            raise ValueError("expected first model")

    def __call__(self, study):
        try:
            result = network.predict(study, self.model)
        except ValueError as exc:
            if "cannot support the RMST horizon" in str(exc):
                return {}
            raise
        return {"initial": np.column_stack([result["mu0"], result["mu1"]])}


def classical(study):
    from scripts.pfn_estimator.classical import predict

    # The earlier implementation takes times as horizon fractions.
    out = predict(study.x, study.a, study.y / study.unit, study.event, study.query, study.outcome)
    return {k: v * study.unit for k, v in out.items() if k != "mean"}


BASE = "03436e07f42a624f6fc305b488925e2669ac9446ff55e3c3e6ce47cb0d16daf3"


class Transformer:
    def __init__(self, checkpoint, device):
        import torch

        from scripts.pfn_estimator.run import model_for
        from scripts.pfn_v5_pilot import disable_cudnn_attention

        if digest(checkpoint) != BASE:
            raise ValueError("need the original 18460820/base research checkpoint")
        disable_cudnn_attention()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = model_for(state, "base", device).eval()

    def __call__(self, study):
        import torch

        model = self.model

        def tensor(x):
            return torch.tensor(x, device=model.centers.device, dtype=torch.float32)

        with torch.inference_mode():
            context, query = tensor(study.x), tensor(study.query)
            logits, _, scale, _ = model(
                context,
                tensor(study.a),
                tensor(study.y / study.unit),
                query,
                M_ctx=context.isnan().float(),
                M_q=query.isnan().float(),
                outcome_type=study.outcome,
                event_ctx=None if study.event is None else tensor(study.event),
            )
            values = model.risk_stats(logits, scale)[0].cpu().double().numpy()
        return {"transformer": values * study.unit}
