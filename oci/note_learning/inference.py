"""Apply a learned history reader to a new study, without auxiliary labels.

The context can be prepared before treatment and responses are available.
The vocabulary, orientation, measurement statistics and all other properties
of the fitted reader remain fixed for every query.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.api import Estimator, _checked, _present

from .directions import Projection
from .full_text import Architecture, FullReader, SequenceStore
from .measurement import Measurement, units
from .reader import vocabulary
from .records import Histories, encode_histories
from .reference import Reference
from .segments import Segments
from .study_space import StudySpace
from .usage import LocalStudy, Usage
from .volume import Coordinates

ARTIFACTS = frozenset(
    ("tokenizer.json", "sequence.pt", "utility.pt", "reference.npz", "basis.npz", "regression.npz")
)


@dataclass(frozen=True)
class LocalMap:
    tokenizer: Segments
    projection: StudySpace | Coordinates

    @property
    def width(self):
        if isinstance(self.projection, Coordinates):
            return len(self.projection.indices)
        return self.projection.aligned.shape[1]

    def local_values(self, x):
        if isinstance(self.projection, Coordinates):
            return self.projection.apply(x, smooth=True)
        return self.projection.apply(x)

    @torch.no_grad()
    def transform(self, histories):
        x = Measurement.transform(self.tokenizer, histories).values()
        ten = torch.as_tensor(x, device=self.projection.center.device)
        return self.local_values(ten).cpu().numpy()


@dataclass(frozen=True)
class LearnedReader:
    tokenizer: object
    sequence: FullReader
    basis: Projection
    prior: Usage
    reference: Reference
    rank: int = 64
    power: float = 2.0
    max_adaptation: int = 4096
    local_method: str = "rotation"

    def __post_init__(self):
        self.basis.validate()
        if (
            not isinstance(self.rank, (int, np.integer))
            or not isinstance(self.max_adaptation, (int, np.integer))
            or self.local_method not in ("volume", "rotation")
            or self.rank < 1
            or self.max_adaptation < 4
            or not np.isfinite(self.power)
            or self.power <= 0.0
            or self.sequence.config.width != len(self.basis.center)
            or self.sequence.config.vocab != self.tokenizer.get_vocab_size()
            or self.device != self.prior.center.device
            or self.sequence.training
            or self.prior.network.training
        ):
            raise ValueError("invalid frozen reader configuration")

    @property
    def device(self):
        return next(self.sequence.parameters()).device

    def encode(self, records):
        if not len(records):
            raise ValueError("an empty cohort cannot define a study")
        _present(records)
        return encode_histories(records, self.tokenizer)

    @torch.no_grad()
    def shared(self, docs):
        docs.validate()
        ok = np.diff(docs.patient) > 0
        result = np.full((docs.n, len(self.basis.singular)), np.nan)
        if ok.any():
            # Host-backed token storage keeps the entire study off the GPU.
            store = SequenceStore(docs, self.sequence.config.vocab, device=self.device, cache=False)
            features = self.sequence.predict(store, patients=48, limit=4096, bf16=False)
            result[ok] = self.basis.transform(features[ok])
        return result

    @torch.no_grad()
    def fit_context(self, docs):
        """Return a frozen map and the matched representations for the context."""
        with torch.autocast(self.device.type, enabled=False):
            return self._prepare(docs)

    def _prepare(self, docs):
        base = self.shared(docs)
        rows = np.flatnonzero(np.diff(docs.patient) > 0)
        if not len(rows):
            raise ValueError("supply at least one nonempty context history")
        if len(rows) < 4:
            return FittedReader(self, None, len(rows), "insufficient histories"), base
        if len(rows) > self.max_adaptation:
            rng = np.random.default_rng(67477)
            rows = np.sort(rng.choice(rows, self.max_adaptation, replace=False))
        full = len(rows) == docs.n
        fit = docs if full else docs.subset(rows)
        tokens = Segments.fit(fit, self.sequence.config.vocab)
        u = units(tokens).astype(np.int64)
        raw = Measurement.transform(tokens, fit).values()
        x = torch.as_tensor(raw, device=self.device)
        if not (x != x[0]).any():
            return FittedReader(self, None, len(rows), "constant histories"), base
        back = torch.as_tensor(self.reference.stats(u), device=self.device)
        stats = LocalStudy.context(x, torch.as_tensor(u, device=self.device), back)
        try:
            rank = min(len(rows) - 1, self.rank)
            if self.local_method == "volume":
                # Each selected vocabulary measurement yields one smoothed
                # coordinate, even for an unusually small local vocabulary.
                space = Coordinates.fit(stats, self.prior, x, rank=rank, power=self.power)
            else:
                space = stats.project(self.prior, x, rank=rank, power=self.power)
        except ValueError as e:
            # An uninformative distribution may have no learned positive
            # evidence. Never replace missing features with query statistics.
            if str(e) not in {
                "no positively aligned measurements",
                "no variable directions",
                "no variable measurements",
            }:
                raise
            return FittedReader(self, None, len(rows), str(e)), base
        local = LocalMap(tokens, space)
        f = FittedReader(self, local, len(rows), "active")
        z = local.local_values(x).cpu().numpy()
        if full:
            return f, np.column_stack([base, z])
        extra = np.full((docs.n, z.shape[1]), np.nan)
        extra[rows] = z
        remaining = np.setdiff1d(np.flatnonzero(np.diff(docs.patient) > 0), rows)
        for j in range(0, len(remaining), 512):
            batch = remaining[j : j + 512]
            extra[batch] = local.transform(docs.subset(batch))
        return f, np.column_stack([base, extra])

    def fit(self, context):
        return self.fit_context(self.encode(context))

    def read(self, context, query):
        fitted, c = self.fit(context)
        q = fitted.read(query)
        info = fitted.diagnostics()
        info.update(
            missing_histories=int(np.isnan(c[:, 0]).sum()),
            missing_query_histories=int(np.isnan(q[:, 0]).sum()),
        )
        return c, q, info


@dataclass(frozen=True)
class FittedReader:
    reader: LearnedReader
    local: LocalMap | None
    n: int
    status: str

    def diagnostics(self):
        return {
            "reader": "learned_history",
            "local_contexts": self.n,
            "shared_columns": len(self.reader.basis.singular),
            "local_columns": 0 if self.local is None else self.local.width,
            "local_method": self.reader.local_method,
            "local_status": self.status,
        }

    @torch.no_grad()
    def transform(self, docs: Histories):
        with torch.autocast(self.reader.device.type, enabled=False):
            return self._transform(docs)

    def _transform(self, docs):
        z = self.reader.shared(docs)
        if self.local is None:
            return z
        stack = []
        for j in range(0, docs.n, 512):
            part = docs if docs.n <= 512 else docs.subset(np.arange(j, min(j + 512, docs.n)))
            stack.append(self.local.transform(part))
        return np.column_stack([z, np.vstack(stack)])

    def read(self, query):
        return self.transform(self.reader.encode(query))


def load(directory, *, device="cpu", max_adaptation=4096):
    """Load a self-contained research model with the learned text frontend."""
    root = Path(directory).resolve(strict=True)
    spec = json.loads((root / "model.json").read_text())
    if spec.get("format") != "learned_history_v1" or set(spec.get("sha256", {})) != ARTIFACTS:
        raise ValueError("wrong model format")
    hashes = spec["sha256"]
    files = {key: _checked(root, key, hashes) for key in ARTIFACTS}
    tokenizer = vocabulary(files["tokenizer.json"])
    token = hashes["tokenizer.json"]
    vocab = tokenizer.get_vocab_size()
    bg = Reference.load(files["reference.npz"], token)
    # Model initialization must not change the caller's dropout sequence.
    with torch.random.fork_rng(devices=[]):
        source = torch.load(files["sequence.pt"], map_location="cpu", weights_only=True)
        sequence = FullReader(Architecture(**source["config"]))
        sequence.load_state_dict(source["reader"], strict=True)
        sequence.to(device).eval()
        utility, meta = Usage.load(files["utility.pt"], device)
    info = meta["info"]
    if (
        source["tokenizer"] != token
        or info["tokenizer"] != token
        or info["vocab"] != vocab
        or info["background_sha"] != hashes["reference.npz"]
    ):
        raise ValueError("incompatible training vocabulary or background")
    basis = Projection.load(files["basis.npz"], hashes["sequence.pt"])
    reader = LearnedReader(
        tokenizer,
        sequence,
        basis,
        utility,
        bg,
        rank=spec["local_rank"],
        power=spec["power"],
        max_adaptation=max_adaptation,
        local_method=spec.get("local_method", "rotation"),
    )
    return Estimator(network.load(files["regression.npz"]), reader)
