"""Encode cleaned dated notes with the PFN's original chunk and numeric paths.

This stage accepts indexed byte-level notes, with the same summary removed as
for the neural reader. There is no phenotype table or outcome input. The
study projection is fitted separately, using only the context patients.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.longitudinal.note_numbers import (
    encode_cohort_notes_and_numbers,
)
from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories

from .confirm_models import digest


def decode(docs, codec, indices):
    rows = []
    for i in indices:
        lo, hi = docs.patient[i : i + 2]
        seq = [
            docs.tokens[docs.ptr[j] : docs.ptr[j + 1]].tolist() for j in range(lo, hi)
        ]
        texts = codec.decode_batch(seq, skip_special_tokens=False)
        if not all(texts):
            raise ValueError("empty note in indexed data")
        notes = [
            {"text": t, "day_from_index": float(d)}
            for t, d in zip(texts, docs.dates[lo:hi], strict=True)
        ]
        rows.append({"notes": notes})
    return rows


def key(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


@torch.inference_mode()
def encode(rows, model, tokenizer, device, batch=768):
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
        batch_size=batch,
        max_length=96,
        unit_counts_out=counts,
    )
    if num is None or stream is None or len(counts) != len(rows):
        raise ValueError("missing stream")
    idx = num.flat_emb_idx
    anchors = num.unique_embs[idx].half().cpu().numpy()
    keys = np.array([key(s) for s in num.unique_templates], dtype=np.uint64)[
        idx.cpu().numpy()
    ]
    pt = num.patient_ids.cpu().numpy()
    n = np.array(stream.note_lengths, dtype=np.int32)
    assert not np.any(pt[1:] < pt[:-1])
    assert not np.any(n < 1)
    note = np.r_[0, n.cumsum()][pt] + num.note_idx.cpu().numpy()
    chunks = stream.chunk_note_idx.cpu().numpy()
    vals = num.values.cpu().numpy()
    if not (
        np.isfinite(vals).all()
        and np.isfinite(anchors).all()
        and np.isfinite(stream.chunk_embs.cpu().numpy()).all()
    ):
        raise ValueError("invalid values")
    return {
        "counts": np.asarray(counts, dtype=np.int32),
        "lengths": n,
        "days": np.concatenate(stream.note_days).astype(np.float32),
        "anchors": anchors,
        "values": vals,
        "keys": keys,
        "pos": num.note_pos.cpu().numpy(),
        "mentions": note.astype(np.int32),
        "chunks": stream.chunk_embs.half().cpu().numpy(),
        "chunk_note": chunks.astype(np.int32),
    }


def run(a):
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.26)
    model = AutoModel.from_pretrained(a.backbone, local_files_only=True).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(a.backbone, local_files_only=True)
    if model.config.hidden_size != 384 or model.config.num_hidden_layers != 6:
        raise ValueError("expected TinyOncBERT")
    codec = vocabulary(a.tokenizer)
    spec = {
        "codec": digest(a.tokenizer),
        "encoder": digest(a.backbone / "model.safetensors"),
        "vocab": digest(a.backbone / "tokenizer.json"),
        "group": a.group,
        "block": a.block,
        "code": digest(Path(__file__)),
    }
    start = time.monotonic()
    for name in a.cohorts:
        base = a.input / name
        docs, ids = Histories.load(base, spec["codec"], a.group)
        target = a.out / a.group / name
        target.mkdir(parents=True, exist_ok=True)
        meta = dict(
            spec, notes=digest(base / "records.npz"), tokens=digest(base / "tokens.bin")
        )
        identity = json.dumps(meta, sort_keys=True)
        print(name, len(ids), "inputs", identity, flush=True)
        for l in range(0, len(ids), a.block):
            if a.limit and l >= a.limit:
                break
            if (l // a.block) % a.parts != a.part:
                continue
            path = target / f"{l:06d}.npz"
            idx = np.arange(l, min(l + a.block, len(ids)))
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    if str(f["identity"]) != identity or not np.array_equal(
                        f["rows"], ids[idx]
                    ):
                        raise ValueError("different export")
                continue
            rows = decode(docs, codec, idx)
            result = encode(rows, model, tok, dev, a.batch)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, identity=identity, rows=ids[idx], **result)
            tmp.replace(path)
            print(
                name,
                idx[-1] + 1,
                len(result["anchors"]),
                len(result["chunks"]),
                result["counts"].sum(0),
                round(path.stat().st_size / 1e6, 1),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "group", choices=["auxiliary", "develop", "indirect", "transport", "extra"]
    )
    p.add_argument("cohorts", nargs="+")
    p.add_argument("--backbone", type=Path, default=Path("lab/tinyoriginal"))
    p.add_argument(
        "--tokenizer", type=Path, default=Path("lab/raw_notes/tokenizer.json")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=768)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if min(a.batch, a.block) <= 0 or not 0 <= a.part < a.parts:
        p.error("invalid partition")
    run(a)
