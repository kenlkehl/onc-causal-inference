"""Optional context-fitted time features in the frozen research estimator.

One source per study. A supplied series takes the place of inferred readings.
No outcomes or treatments are passed to channel selection or basis fitting.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.api import _checked
from oci.trajectory_learning.inference import SeriesEstimator, _append
from oci.trajectory_learning.observations import Records

from . import irregular_basis, random_curves
from .number_inference import JoinedReader
from .pairing import Tagger

VERSION = "measurement_mentions_v1"
MODES = ("curves", "modes")
MIN_PROBABILITY = 0.80


def paths(records, n, mode, confidence=None):
    """Apply the transport-study convention and explicitly report an empty fit."""
    if mode not in MODES:
        raise ValueError("expected curves or modes")
    if n < 2 or n >= records.n:
        raise ValueError("need separate study and prediction patients")
    try:
        if mode == "curves":
            z, schema = random_curves.features(records, n, confidence)
        else:
            fit = irregular_basis.Basis.fit(records, n, confidence)
            schema = tuple(m.key for m in fit.modes)
            z = fit.transform(records, confidence)
    except ValueError as exc:
        if str(exc) != "not enough repeated measurements":
            raise
        schema = ()
        z = np.empty((records.n, 0), dtype=float)
    if z.shape != (records.n, 4 * len(schema)) or np.isinf(z).any():
        raise ValueError("invalid trajectory features")
    # Summarize support without disclosing individual values or sparse channel names.
    used = np.isin(records.channel, [records.keys.index(k) for k in schema])
    available = np.isfinite(z[:, ::4]).sum(axis=1)
    info = {
        "mode": mode,
        "source": "series" if confidence is None else "notes",
        "status": "active" if len(schema) else "insufficient_repeats",
        "channels": len(schema),
        "columns": z.shape[1],
    }
    for split, subset, cover in [
        ("context", records.row < n, available[:n]),
        ("query", records.row >= n, available[n:]),
    ]:
        info[split] = {
            "readings": int(subset.sum()),
            "in_selected_channels": int((subset & used).sum()),
            "patients": len(cover),
            "with_data": int((cover > 0).sum()),
            "mean_channels": float(cover.mean()),
        }
    return z, info


@dataclass(frozen=True)
class Mentions:
    tagger: Tagger
    mode: str
    model_id: str

    def __call__(self, n, q):
        return Trace(self, n, q)


class Trace:
    """Keep only the matched scalars. Discard language embeddings at batch end."""

    def __init__(self, reader, n, q):
        if min(n, q) < 1 or reader.tagger.training:
            raise ValueError(
                "expected a frozen measurement reader and separate patients"
            )
        self.reader, self.n, self.q = reader, n, q
        self.parts = []
        self.seen = np.zeros(n + q, dtype=bool)

    def context(self, indices, batch):
        self._collect(indices, batch, 0, self.n)

    def query(self, indices, batch):
        self._collect(indices, batch, self.n, self.q)

    @torch.inference_mode()
    def _collect(self, indices, batch, start, size):
        rows = np.asarray(indices)
        if (
            rows.shape != (len(batch.lengths),)
            or rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= size)
            or len(np.unique(rows)) != len(rows)
            or self.seen[start + rows].any()
        ):
            raise ValueError("repeated or out-of-range patient")
        self.seen[start + rows] = True
        if len(batch.anchors) != len(batch.values) or len(batch.mention_note) != len(
            batch.values
        ):
            raise ValueError("misaligned numbers")
        owner = np.repeat(start + rows, batch.lengths)
        notes = batch.mention_note.detach().cpu().numpy()
        if (
            len(batch.days) != len(owner)
            or np.any(notes < 0)
            or np.any(notes >= len(owner))
        ):
            raise ValueError("misaligned mentions")
        for j in range(0, len(notes), 16384):
            limit = j + 16384
            p = self.reader.tagger(batch.anchors[j:limit]).softmax(1)
            score, label = p.max(1)
            if not torch.isfinite(score).all():
                raise ValueError("non-finite measurement confidence")
            keep = (label > 0) & (score >= MIN_PROBABILITY)
            pick = notes[j:limit][keep.cpu().numpy()]
            if len(pick):
                self.parts.append(
                    (
                        owner[pick].astype(np.int32),
                        (label[keep] - 1).cpu().numpy().astype(np.int32),
                        batch.days[pick],
                        batch.values[j:limit][keep].cpu().numpy(),
                        score[keep].cpu().numpy(),
                    )
                )

    def measurements(self):
        def vector(index, dtype):
            if not self.parts:
                return np.empty(0, dtype=dtype)
            return np.concatenate([p[index] for p in self.parts]).astype(
                dtype, copy=False
            )

        data = Records(
            self.n + self.q,
            self.reader.tagger.channels,
            vector(0, np.int32),
            vector(1, np.int32),
            vector(2, np.float32),
            vector(3, np.float32),
        )
        return data, vector(4, np.float32)

    def finish(self):
        data, score = self.measurements()
        z, info = paths(data, self.n, self.reader.mode, score)
        info.update(model_id=self.reader.model_id, min_probability=MIN_PROBABILITY)
        return z, info


@dataclass(frozen=True)
class WithSeriesPaths(SeriesEstimator):
    mode: str = "curves"

    def study(self, *, series=None, query_series=None, **inputs):
        study, info = super().study(series=series, query_series=query_series, **inputs)
        n = len(study.a)
        data = Records.from_series([*series, *query_series])
        z, info["time_features"] = paths(data, n, self.mode)
        return replace(
            study,
            x=_append(study.x, z[:n], study.embedded),
            query=_append(study.query, z[n:], study.embedded),
        ), info


def validate(spec, numeric):
    if (
        spec.get("format") != VERSION
        or set(spec.get("sha256", {})) != {"mentions.pt"}
        or spec.get("backbone") != numeric["backbone"]
        or spec.get("history_codec") != numeric["history_codec"]
        or spec.get("threshold") != MIN_PROBABILITY
        or not isinstance(spec.get("channels"), int)
        or not 1 <= spec["channels"] <= 62
        or spec.get("width") != 160
    ):
        raise ValueError("mismatched measurement tagger")


def attach(model, numbers, *, mode, tagger=None):
    """Use the separate recorded measurements when present, otherwise extract from text."""
    if (
        mode not in MODES
        or not isinstance(model.reader, JoinedReader)
        or model.reader.timeline is not None
    ):
        raise ValueError("attach once to the numeric study reader")
    if isinstance(model, SeriesEstimator):
        if tagger is not None:
            raise ValueError("a separate series already supplies the measurements")
        return WithSeriesPaths(model.model, model.reader, model.trajectories, mode)
    if tagger is None:
        raise ValueError(
            "text trajectories require the matching pre-trained mention tagger"
        )
    root = Path(tagger).resolve(strict=True)
    spec = json.loads((root / "model.json").read_text())
    ref = json.loads((Path(numbers) / "model.json").read_text())
    validate(spec, ref)
    path = _checked(root, "mentions.pt", spec["sha256"])
    # Class indices follow the lexical channel order used to break ties in training.
    labels = tuple(f"channel_{i:02}" for i in range(spec["channels"]))
    with torch.random.fork_rng(devices=[]):
        net = Tagger(labels, spec["width"])
        net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
    timeline = Mentions(
        net.to(model.reader.numbers.device).eval(), mode, spec["sha256"]["mentions.pt"]
    )
    return replace(model, reader=replace(model.reader, timeline=timeline))
