"""Optional learned summaries of unevenly sampled pretreatment measurements."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.api import Estimator, _checked
from oci.note_learning.directions import Projection

from . import encoder
from .observations import Records
from .panel import Scale, Store


@dataclass(frozen=True)
class Reader:
    net: encoder.Encoder
    scale: Scale
    projection: Projection

    def __post_init__(self):
        self.projection.validate()
        if (
            self.net.training
            or len(self.scale.keys) != self.net.cfg.channels
            or len(self.projection.center) != self.net.cfg.width
        ):
            raise ValueError("incompatible temporal reader")

    def read(self, histories, *, context=False):
        records = Records.from_series(histories)
        lookup = set(self.scale.keys)
        matched = np.asarray([k in lookup for k in records.keys], dtype=bool)
        found = matched[records.channel]
        present = np.bincount(records.row[found], minlength=records.n) > 0
        # Fail loudly on a naming or unit mismatch for the entire context.
        # Individual absent histories are explicitly missing in every coordinate.
        if context and not present.any():
            raise ValueError("no context series match trained channel names and units")
        device = next(self.net.parameters()).device
        with torch.autocast(device.type, enabled=False):
            latent = encoder.read(self.net, Store([records], self.scale, device))
        z = self.projection.transform(latent)
        z[~present] = np.nan
        return z, {
            "channels": len(np.unique(records.channel[found])),
            "matched": int(found.sum()),
            "unrecognized": int((~found).sum()),
            "missing": int((~present).sum()),
        }


def load(directory, *, device="cpu"):
    root = Path(directory).resolve(strict=True)
    meta = json.loads((root / "model.json").read_text())
    hashes = meta["sha256"]
    if meta.get("format") != "learned_series_v1" or set(hashes) != {"trajectory.pt", "basis.npz"}:
        raise ValueError("unknown learned series bundle")
    net, scale, _ = encoder.load(_checked(root, "trajectory.pt", hashes), device=device)
    proj = Projection.load(_checked(root, "basis.npz", hashes), hashes["trajectory.pt"])
    if list(scale.keys) != meta.get("channels") or len(proj.singular) != meta.get("outputs"):
        raise ValueError("temporal model schema mismatch")
    return Reader(net, scale, proj)


def _append(x, extra, embedded):
    cut = x.shape[1] - embedded
    return np.column_stack([x[:, :cut], extra, x[:, cut:]])


@dataclass(frozen=True)
class SeriesEstimator(Estimator):
    """Use the frozen base model. A trailing embedding stays in its original position."""

    trajectories: Reader | None = None

    def study(self, *, series=None, query_series=None, **inputs):
        if self.trajectories is None or series is None or query_series is None:
            raise ValueError("supply learned reader and both series arrays")
        if len(series) != len(inputs["treatment"]):
            raise ValueError("unaligned series")
        c, left = self.trajectories.read(series, context=True)
        q, right = self.trajectories.read(query_series)
        if all(inputs.get(k) is None for k in ("x", "notes", "streams")):
            if (
                inputs.get("embedded", 0) != 0
                or inputs.get("embedding_rank") is not None
                or any(
                    inputs.get(k) is not None for k in ("query_x", "query_notes", "query_streams")
                )
            ):
                raise ValueError("an embedding requires aligned input tables")
            inputs.update(x=c, query_x=q)
            study, info = super().study(**inputs)
        else:
            study, info = super().study(**inputs)
            if len(q) != len(study.query):
                raise ValueError("unaligned query series")
            study = replace(
                study,
                x=_append(study.x, c, study.embedded),
                query=_append(study.query, q, study.embedded),
            )
        info.update(
            series_channels=left["channels"],
            series_columns=c.shape[1],
            series_reader="learned_series_v1",
            series_context=left,
            series_query=right,
        )
        return study, info


def attach(model, directory, *, device="cpu"):
    return SeriesEstimator(model.model, model.reader, load(directory, device=device))
