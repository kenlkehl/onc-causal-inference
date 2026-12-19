"""Paired histories for learning from raw observations only.

Use the training cohort index to reserve cancer families and link people.
The target side consists solely of dated pretreatment measurements. This
reader has no path to the simulator's clinical table or treatment trials.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from oci.note_learning.full_text import SequenceStore
from oci.note_learning.records import Histories
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale, Store

from .confirm_models import digest
from .raw_histories import read_tokenizer, split
from .sequence_trials import digest as people
from .series_fit import partitions


def pair(folder, series, site, name, token, expected):
    history, ids = Histories.load(folder / site / name, token, site)
    # The series cache follows the index file, while tokenized patients
    # can be in another order. Reindex numeric observations onto text rows.
    order = np.argsort(ids)
    if len(np.unique(expected)) != len(expected) or not np.array_equal(
        ids[order], np.sort(expected)
    ):
        raise ValueError("misaligned note histories")
    rows = order[np.argsort(np.argsort(expected))]
    if not np.array_equal(ids[rows], expected):
        raise ValueError("misaligned note histories")
    time = Records.load(
        series / ("develop" if site == "indirect" else site) / (name + ".npz"), expected
    )
    return history, replace(time, row=rows[time.row]), rows


def combine(docs):
    lengths = np.concatenate([np.diff(t.ptr) for t in docs])
    counts = np.concatenate([np.diff(t.patient) for t in docs])
    history = Histories(
        np.concatenate([t.tokens for t in docs]),
        np.r_[0, lengths.cumsum()],
        np.concatenate([t.dates for t in docs]),
        np.r_[0, counts.cumsum()],
    )
    history.validate()
    return history


@dataclass
class Dataset:
    text: SequenceStore
    time: Store
    site: np.ndarray
    train: np.ndarray
    held: np.ndarray
    reference: np.ndarray
    scale: Scale
    meta: dict

    def batch(self, index, length):
        return self.text.pack(index, length), self.time.batch(index)


def build(a):
    vocab = read_tokenizer(a.data / "tokenizer.json").get_vocab_size()
    token = digest(a.data / "tokenizer.json")
    cohorts = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(cohorts)
    pairs = [pair(a.data, a.series, "auxiliary", name, token, rows) for name, rows in cohorts]
    all_docs, records, maps = zip(*pairs, strict=True)
    docs = combine(all_docs)
    offset = np.r_[0, np.cumsum([d.n for d in all_docs])]
    order = np.concatenate([m + b for b, m in zip(offset[:-1], maps, strict=True)])
    if not np.array_equal(np.sort(order), np.arange(len(ids))):
        raise ValueError("unmatched histories")
    lookup = order[tr]
    fit = np.zeros(len(site), bool)
    fit[lookup] = True
    scale = Scale.fit(records, np.split(fit, offset[1:-1]))
    device = torch.device(a.device)
    text = SequenceStore(docs, vocab, device=device, cache=device.type == "cuda")
    time = Store(records, scale, device)
    if text.sizes(a.length).min() < 1 or time.n != len(ids):
        raise ValueError("incomplete paired data")
    meta = {
        "vocab": vocab,
        "tokenizer": token,
        "train_sha": people(ids[tr]),
        "valid_sha": people(ids[va]),
        "ref_sha": people(ids[r]),
        "order": people(order),
        "contexts": len(cohorts),
        "tokens": len(docs.tokens),
        "notes": len(docs.dates),
        "events": len(time.x),
        "training": len(tr),
        "valid": len(va),
        "reference": len(r),
        "series": {name: digest(a.series / "auxiliary" / (name + ".npz")) for name, _ in cohorts},
    }
    return Dataset(text, time, site, lookup, order[va], order[r], scale, meta)
