"""Apply a learned text reader to complete histories with bounded device memory."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .neural import Reader, Settings
from .records import encode_histories


def vocabulary(path):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(path))
    t.encode_special_tokens = True
    if t.get_vocab_size() > 65535 or t.token_to_id("<pad>") != 0 or t.token_to_id("<mask>") != 1:
        raise ValueError("invalid tokenizer")
    if t.padding or t.truncation:
        raise ValueError("expected complete documents")
    return t


def reduce_attention(logit, value, starts):
    """Each segment has at least one item. The key preserves attention mass."""
    starts = np.asarray(starts, dtype=np.int64)
    if (
        value.shape != logit.shape
        or not len(starts)
        or starts[0] != 0
        or starts[-1] >= len(value)
        or (np.diff(starts) <= 0).any()
    ):
        raise ValueError("invalid attention segments")
    counts = np.diff(np.r_[starts, len(value)])
    high = np.maximum.reduceat(logit, starts, axis=0)
    mass = np.exp(logit - np.repeat(high, counts, axis=0))
    den = np.add.reduceat(mass, starts, axis=0)
    mean = np.add.reduceat(mass * value, starts, axis=0) / den
    logsum = high + np.log(den)
    return logsum, mean


def attend_notes(l, v, patient):
    valid = np.flatnonzero(np.diff(patient) > 0)
    result = np.full((len(patient) - 1, v.shape[1]), np.nan, dtype=np.float32)
    if len(valid):
        result[valid] = reduce_attention(l, v, patient[valid])[1]
    return result


@torch.no_grad()
def read_vectors(reader, data, *, batch=512, bf16=False, per_note=False):
    """Use all notes, giving each one unit of initial mass.

    Every training view samples one window per note. The full read averages
    over those windows before combining across notes. The ratio of attention
    sums need not equal the mean of sampled attention ratios.
    """
    if batch < 1:
        raise ValueError("invalid batch size")
    if reader.training:
        raise ValueError("disable training before prediction")
    data.validate()
    device = next(reader.parameters()).device
    c = reader.config
    length = c.length
    if len(data.tokens) and (data.tokens.max() >= c.vocab or data.tokens.min() < 2):
        raise ValueError("token outside model vocabulary")
    windows = (np.diff(data.ptr) + length - 1) // length
    offsets = np.r_[0, np.cumsum(windows)]
    shape = (len(data.dates), c.width)
    logits = np.empty(shape, np.float32)
    values = np.empty(shape, np.float32)
    start = 0
    while start < len(windows):
        end = min(
            len(windows),
            max(start + 1, np.searchsorted(offsets, offsets[start] + 32768, side="right") - 1),
        )
        ids = np.repeat(np.arange(start, end), windows[start:end])
        index = np.arange(len(ids)) - (offsets[ids] - offsets[start])
        ranges = offsets[start:end] - offsets[start]
        keys = np.empty((len(ids), c.width), np.float32)
        vals = np.empty_like(keys)
        for j in range(0, len(ids), batch):
            b = slice(j, j + batch)
            tokens, clock = data.take(ids[b], index[b], length)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logit, value, _ = reader.windows(
                    torch.as_tensor(tokens, device=device), torch.as_tensor(clock, device=device)
                )
            keys[b] = logit.float().cpu().numpy()
            vals[b] = value.float().cpu().numpy()
        l, v = reduce_attention(keys, vals, ranges)
        logits[start:end] = l - np.log(windows[start:end, None])
        values[start:end] = v
        start = end
    if not (np.isfinite(values).all() and np.isfinite(logits).all()):
        raise FloatingPointError("nonfinite note representations")
    z = attend_notes(logits, values, data.patient)
    h = reader.embed(torch.from_numpy(z).to(device)).cpu().numpy()
    out = {"pooled": z, "projected": h}
    if per_note:
        out.update(
            logits=logits, values=values, patients=data.patient.copy(), days=data.dates.copy()
        )
    return out


@dataclass(frozen=True)
class NeuralReader:
    tokenizer: object
    reader: Reader
    digest: str

    @classmethod
    def load(cls, file, tokenizer, *, device="cpu"):
        blob = torch.load(file, weights_only=True, map_location="cpu")
        td = sha256(Path(tokenizer).read_bytes()).hexdigest()
        t = vocabulary(tokenizer)
        c = Settings(**blob["settings"])
        if td != blob["tokenizer"] or c.vocab != t.get_vocab_size():
            raise ValueError("wrong neural reader vocabulary")
        module = Reader(c)
        module.load_state_dict(blob["reader"], strict=True)
        return cls(t, module.to(device).eval(), td)

    def features(self, histories, *, batch=512, bf16=False, per_note=False):
        data = encode_histories(histories, self.tokenizer)
        return read_vectors(self.reader, data, batch=batch, bf16=bf16, per_note=per_note)
