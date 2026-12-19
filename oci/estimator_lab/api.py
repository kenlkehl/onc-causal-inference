"""A research estimator from observed study data and dated notes.

Both treatment groups must be present in the context. Rows in the query can
be scored together or separately. Treatment 1 minus treatment 0 defines the
sign of the reported effect. No simulator or benchmark is imported here.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import network
from .orient import Orientation
from .study import Study


def _checked(root, name, digests):
    if not isinstance(name, str) or name not in digests or Path(name).name != name:
        raise ValueError("unexpected artifact name")
    path = (root / name).resolve(strict=True)
    if path.parent != root or not path.is_file():
        raise ValueError("artifact outside bundle")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digests[name]:
            raise ValueError(f"damaged model component {name}")
    return path


def _validate(history):
    if history is None or len(history) == 0:
        return False
    for note in history:
        if not isinstance(note, dict) or not isinstance(note.get("text"), str):
            raise TypeError("supply dated text as a list of note dictionaries per patient")
        value = note.get("day_from_index")
        if (
            not isinstance(value, (np.floating, np.integer, float, int))
            or not np.isfinite(value)
            or value > 0
        ):
            raise ValueError("need finite pretreatment days relative to index")
    return any(note["text"].strip() for note in history)


def _present(records):
    return np.asarray([j for j, h in enumerate(records) if _validate(h)], dtype=int)


@dataclass(frozen=True)
class TextReader:
    encoders: tuple
    transform: Orientation
    background: object = None
    local_width: int = 0

    def _neural(self, records, present):
        x = np.full((len(records), self.transform.matrix.shape[1]), np.nan)
        if len(present):
            valid = [records[j] for j in present]
            raw = np.column_stack([encoder.encode(valid) for encoder in self.encoders])
            x[present] = self.transform.apply(raw).astype(np.float32)
        return x

    def read(self, context, query):
        from .opposition import Opposition

        if len(context) == 0 or len(query) == 0:
            raise ValueError("expected both context and query")
        a, b = _present(context), _present(query)
        if not len(a):
            raise ValueError("supply at least one nonempty context history")
        c = self._neural(context, a)
        q = self._neural(query, b)
        fitted = None
        if self.local_width and len(a) >= 10:
            valid = [context[j] for j in a]
            fitted = Opposition.fit(valid, self.background, width=self.local_width)
            if len(fitted.paired):
                cl = np.full((len(c), len(fitted.paired)), np.nan)
                ql = np.full((len(q), len(fitted.paired)), np.nan)
                cl[a] = fitted.transform(valid)
                if len(b):
                    ql[b] = fitted.transform([query[j] for j in b])
                c = np.column_stack([c, cl])
                q = np.column_stack([q, ql])
        stats = {
            "missing_histories": len(c) - len(a),
            "missing_query_histories": len(q) - len(b),
            "neural_columns": self.transform.matrix.shape[1],
            "local_columns": 0 if fitted is None else len(fitted.paired),
            "opposing_pairs": 0 if fitted is None else int(fitted.paired.sum()),
        }
        return c, q, stats


@dataclass(frozen=True)
class Estimator:
    model: dict
    reader: TextReader | None = None

    @classmethod
    def load(cls, directory, *, device="cpu", with_text=True):
        """Load a local study model. Check each file before using it."""
        root = Path(directory).resolve(strict=True)
        spec = json.loads((root / "model.json").read_text())
        if spec["version"] != 1:
            raise ValueError("unknown bundle version")

        def artifact(name):
            return _checked(root, name, spec["sha256"])

        model = network.load(artifact(spec["regression"]))
        cfg = spec.get("reader")
        if not with_text or cfg is None:
            return cls(model)
        from .lexical import LexicalEncoder
        from .phrases import Background

        enc = tuple(LexicalEncoder.load(artifact(k), device) for k in cfg["encoders"])
        transform = Orientation.load(artifact(cfg["orientation"]))
        d = sum(e.direct.out_features for e in enc)
        if (
            d < 1
            or transform.center.shape != (d,)
            or transform.matrix.ndim != 2
            or transform.matrix.shape[0] != d
            or not np.isfinite(transform.matrix).all()
            or not np.isfinite(transform.center).all()
        ):
            raise ValueError("invalid text projection")
        size = cfg.get("local_width", 0)
        if not isinstance(size, int) or size < 0:
            raise ValueError("invalid local width")
        background = Background.load(artifact(cfg["background"])) if size else None
        return cls(model, TextReader(enc, transform, background, size))

    def study(
        self,
        *,
        treatment,
        y,
        endpoint,
        x=None,
        query_x=None,
        notes=None,
        query_notes=None,
        event=None,
        horizon=None,
        embedded=0,
    ):
        """Construct exactly the features that will enter the fitted regression.

        Use a 2D table for each group of patients when structured columns
        are available. Text alone requires only notes for both groups. The
        optional embedded count refers to trailing features of the supplied
        table, and is independent of text learned by this reader.
        """
        if (x is None) != (query_x is None) or (notes is None) != (query_notes is None):
            raise ValueError("context and query sources differ")
        if x is None and notes is None:
            raise ValueError("supply a table, histories, or both")
        n = len(treatment)
        info = {}
        if x is None:
            x = np.empty((n, 0))
            query_x = np.empty((len(query_notes), 0))
        x = np.asarray(x, dtype=float)
        query_x = np.asarray(query_x, dtype=float)
        if x.ndim != 2 or len(x) != n or query_x.ndim != 2 or x.shape[1] != query_x.shape[1]:
            raise ValueError("unaligned tables")
        if not isinstance(embedded, (int, np.integer)) or not 0 <= embedded <= x.shape[1]:
            raise ValueError("invalid trailing embedding")
        if notes is not None:
            if self.reader is None:
                raise ValueError("this bundle has no text encoder")
            if len(notes) != n or len(query_notes) != len(query_x):
                raise ValueError("unaligned histories")
            context, query, info = self.reader.read(notes, query_notes)
            cut = x.shape[1] - embedded
            x = np.column_stack([x[:, :cut], context, x[:, cut:]])
            query_x = np.column_stack([query_x[:, :cut], query, query_x[:, cut:]])
        s = Study(x, treatment, y, query_x, endpoint, event, horizon, embedded)
        return s, info

    def predict(self, *, diagnostics=False, **inputs):
        """Return conditional means under 0 and 1, their difference, and its mean.

        The result targets the supplied query cohort. A larger estimate may
        be good or bad depending on the response definition. Causal
        interpretation requires exchangeability, overlap and consistency,
        plus assumptions about censoring for restricted survival time.
        """
        s, info = self.study(**inputs)
        pred = network.predict(s, self.model, diagnostics=diagnostics)
        if diagnostics:
            pred.update(info)
            pred["context_by_arm"] = [int(np.sum(s.a == v)) for v in (0, 1)]
        return pred
