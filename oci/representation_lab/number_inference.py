"""Optional frozen numeric note encoder for the research study estimator.

Only prior notes and their dates enter this reader. The matched projection
is fitted before loading. No calibration against the prediction cohort.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.api import _checked, _present
from oci.longitudinal.note_numbers import encode_cohort_notes_and_numbers
from oci.note_learning.directions import Projection
from oci.note_learning.inference import LearnedReader

from .readers import Config, PFNReader
from .streams import Batch

VERSION = "research_note_numbers_v1"
BACKBONE = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
PARAMETERS = ("pooling.pt", "axes.npz")


def ordered(records):
    """Validate dates even for blank notes. Preserve order for same-day entries."""
    _present(records)
    return [
        sorted(
            (
                {"text": d["text"], "day_from_index": float(d["day_from_index"])}
                for d in (patient or ())
                if d["text"].strip()
            ),
            key=lambda d: d["day_from_index"],
        )
        for patient in records
    ]


def decoded(docs, codec, indices):
    """Reproduce the indexed byte-level input to the frozen backbone."""
    rows = []
    for r in indices:
        lo, hi = docs.patient[r : r + 2]
        seq = [
            docs.tokens[docs.ptr[j] : docs.ptr[j + 1]].tolist() for j in range(lo, hi)
        ]
        strings = codec.decode_batch(seq, skip_special_tokens=False)
        if not all(strings):
            raise ValueError("empty input to the numeric encoder")
        rows.append(
            {
                "notes": [
                    {"text": text, "day_from_index": float(day)}
                    for text, day in zip(strings, docs.dates[lo:hi], strict=True)
                ]
            }
        )
    return rows


def packed(num, stream, device):
    """Use the same rounding and stable within-note order as the archived inputs."""
    lengths = np.array(stream.note_lengths, dtype=np.int64)
    if lengths.ndim != 1 or len(lengths) < 1 or np.any(lengths < 1):
        raise ValueError("expected at least one note per presented patient")
    starts = np.r_[0, lengths.cumsum()]
    days = np.concatenate(stream.note_days).astype(np.float32, copy=False)
    pat = num.patient_ids.detach().cpu().numpy()
    note = num.note_idx.detach().cpu().numpy()
    if (
        np.any(pat < 0)
        or np.any(pat >= len(lengths))
        or np.any(note < 0)
        or np.any(note >= lengths[pat])
        or len(days) != starts[-1]
        or np.any(days > 0.0)
        or not np.isfinite(days).all()
    ):
        raise ValueError("numeric mentions or dates do not match the note index")
    mention = starts[pat] + note
    unit = stream.chunk_note_idx.detach().cpu().numpy()
    if np.any(unit < 0) or np.any(unit >= len(days)):
        raise ValueError("chunk has no corresponding note")
    u = np.argsort(unit, kind="stable")
    m = np.argsort(mention, kind="stable")
    anchors = num.unique_embs[num.flat_emb_idx]
    chunks = stream.chunk_embs
    if (
        len(chunks) != len(unit)
        or len(anchors) != len(mention)
        or len(num.values) != len(mention)
    ):
        raise ValueError("incomplete embeddings")
    data = Batch(
        lengths,
        days,
        chunks[u].to(device=device, dtype=torch.float16),
        torch.as_tensor(unit[u], device=device, dtype=torch.long),
        anchors[m].to(device=device, dtype=torch.float16),
        num.values[m].to(device=device, dtype=torch.float32),
        torch.as_tensor(mention[m], dtype=torch.long, device="cpu"),
    )
    if not all(
        torch.isfinite(x).all().item() for x in (data.chunks, data.anchors, data.values)
    ):
        raise ValueError("non-finite quantity or language embedding")
    return data


def chunked(rows, model, tokenizer, device, *, block):
    counts = []
    _, _, num, stream = encode_cohort_notes_and_numbers(
        rows,
        model,
        tokenizer,
        device,
        need_sent=False,
        need_num=True,
        need_note_stream=True,
        need_chunk_stream=True,
        balanced_sentences=True,
        max_sentences=2048,
        note_chunk_tokens=64,
        batch_size=block,
        max_length=96,
        unit_counts_out=counts,
    )
    if (
        num is None
        or stream is None
        or len(counts) != len(rows)
        or len(rows) != len(stream.note_lengths)
    ):
        raise ValueError("incomplete note stream")
    return packed(num, stream, device), np.asarray(counts, dtype=np.int64)


@dataclass(frozen=True)
class NumericReader:
    encoder: torch.nn.Module
    tokenizer: object
    pooling: PFNReader
    axes: Projection
    patients: int = 16
    block: int = 384

    def __post_init__(self):
        self.axes.validate()
        if (
            min(self.patients, self.block) < 1
            or self.encoder.training
            or self.pooling.training
            or self.pooling.cfg.kind != "pfn"
            or len(self.axes.center) != self.pooling.cfg.width
        ):
            raise ValueError("incompatible numeric reader")

    @property
    def device(self):
        return next(self.pooling.parameters()).device

    @torch.inference_mode()
    def transform(self, docs, codec, *, capture=None):
        docs.validate()
        present = np.flatnonzero(np.diff(docs.patient) > 0)
        columns = len(self.axes.singular)
        out = np.full((docs.n, columns), np.nan, dtype=np.float32)
        total = kept = truncated = mentions = 0
        with torch.autocast(self.device.type, enabled=False):
            for first in range(0, len(present), self.patients):
                idx = present[first : first + self.patients]
                rows = decoded(docs, codec, idx)
                data, counts = chunked(
                    rows, self.encoder, self.tokenizer, self.device, block=self.block
                )
                if counts.shape != (len(idx), 2) or np.any(counts[:, 0] > counts[:, 1]):
                    raise ValueError("invalid chunk counts")
                kept += int(counts[:, 0].sum())
                total += int(counts[:, 1].sum())
                truncated += int((counts[:, 0] < counts[:, 1]).sum())
                mentions += len(data.values)
                state = self.pooling(data).float().cpu().numpy()
                out[idx] = self.axes.transform(state)
                if capture is not None:
                    capture(idx, data)
        if not np.isfinite(out[present]).all():
            raise ValueError("invalid numeric representation")
        return out, {
            "available": len(present),
            "missing": docs.n - len(present),
            "mentions": mentions,
            "chunks": kept,
            "total_chunks": total,
            "truncated": truncated,
            "columns": columns,
        }


@dataclass(frozen=True)
class JoinedReader:
    history: LearnedReader
    numbers: NumericReader
    timeline: object | None = None

    def read(self, context, query):
        """Fit the local word transformation on the study only."""
        ctx = self.history.encode(ordered(context))
        test = self.history.encode(ordered(query))
        frozen, left = self.history.fit_context(ctx)
        right = frozen.transform(test)
        info = frozen.diagnostics()
        codec = self.history.tokenizer
        if self.timeline is None:
            extra, used = self.numbers.transform(ctx, codec)
            other, applied = self.numbers.transform(test, codec)
        else:
            # Each study gets fresh state. Use the same language-model pass for
            # the amount attention and the optional measurement histories.
            trace = self.timeline(ctx.n, test.n)
            extra, used = self.numbers.transform(ctx, codec, capture=trace.context)
            other, applied = self.numbers.transform(test, codec, capture=trace.query)
            z, info["time_features"] = trace.finish()
            extra = np.column_stack([extra, z[: ctx.n]])
            other = np.column_stack([other, z[ctx.n :]])
        info.update(
            reader="history_and_amounts",
            numeric_context=used,
            numeric_query=applied,
            missing_histories=used["missing"],
            missing_query_histories=applied["missing"],
        )
        return np.column_stack((left, extra)), np.column_stack((right, other)), info


def load(root, backbone, *, device="cpu", patients=16, block=384):
    """Load validated local artifacts only. No network, fitting or checkpoint resume."""
    from transformers import AutoTokenizer, BertModel

    root = Path(root).resolve(strict=True)
    backbone = Path(backbone).resolve(strict=True)
    spec = json.loads((root / "model.json").read_text())
    if (
        spec.get("format") != VERSION
        or set(spec.get("sha256", {})) != set(PARAMETERS)
        or set(spec.get("backbone", {})) != set(BACKBONE)
    ):
        raise ValueError("unknown number encoder bundle")
    for name in BACKBONE:
        _checked(backbone, name, spec["backbone"])
    artifacts = {k: _checked(root, k, spec["sha256"]) for k in PARAMETERS}
    axes = Projection.load(artifacts["axes.npz"], spec["sha256"]["pooling.pt"])
    cfg = Config(**spec["config"])
    if cfg.kind != "pfn" or cfg.width != 128 or axes.basis.shape != (128, 80):
        raise ValueError("wrong model dimensions")
    with torch.random.fork_rng(devices=[]):
        encoder = BertModel.from_pretrained(
            backbone, local_files_only=True, use_safetensors=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            backbone, local_files_only=True, trust_remote_code=False
        )
        pooling = PFNReader(cfg)
        state = torch.load(
            artifacts["pooling.pt"], map_location="cpu", weights_only=True
        )
        pooling.load_state_dict(state, strict=True)
    if encoder.config.hidden_size != 384 or encoder.config.num_hidden_layers != 6:
        raise ValueError("expected the frozen six-layer encoder")
    return NumericReader(
        encoder.to(device).eval(),
        tokenizer,
        pooling.to(device).eval(),
        axes,
        patients,
        block,
    )


def attach(model, root, backbone, *, patients=16, block=384):
    """Attach the frozen encoder to a loaded learned-history estimator."""
    if not isinstance(model.reader, LearnedReader):
        raise TypeError("expected the matched learned history reader")
    spec = json.loads((Path(root) / "model.json").read_text())
    if model.reader.reference.tokenizer != spec["history_codec"]:
        raise ValueError("different history tokenizer")
    numeric = load(
        root, backbone, device=model.reader.device, patients=patients, block=block
    )
    return replace(model, reader=JoinedReader(model.reader, numeric))
