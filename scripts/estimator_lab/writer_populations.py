"""Matched populations for a change of note writer.

Only the frozen BPE vocabulary has been trained on both styles. The first
network and all its auxiliary labels use writer one. The second uses writer
two. The mixed condition sees the same numbers per cohort and split.
"""

import json

import numpy as np
import torch

from oci.learned_axes.parallel import paired_targets
from oci.note_learning.records import Histories
from oci.note_learning.response import labels

from .confirm_models import digest
from .coverage import writer
from .event_train import trials
from .paired_histories import combine
from .raw_histories import read_tokenizer, split
from .sequence_trials import digest as people
from .series_fit import partitions

WRITERS = ("gemma", "nemotron")
SOURCES = (*WRITERS, "mixed")


def origin(root, corpus):
    info = json.loads((corpus / "manifest.json").read_text())["writer"]
    if info["gemma_share"] != 0.50 or set(info["members"]) != set(WRITERS):
        raise ValueError("need original paired-writer corpus")
    names = json.loads((root / "train" / "patient_ids.json").read_text())
    if len(set(names)) != len(names):
        raise ValueError("patient IDs must include a site")
    return np.array([writer(info, int(k.split(":")[1])) for k in names])


def matched(identity, source, seed):
    if source not in SOURCES or identity.ndim != 1 or not np.isin(identity, WRITERS).all():
        raise ValueError("unmatched writers")
    rng = np.random.default_rng(seed)
    left, right = [rng.permutation(np.flatnonzero(identity == name)) for name in WRITERS]
    m = min(len(left), len(right)) // 2
    if m < 16:
        raise ValueError("not enough histories")
    if source == WRITERS[0]:
        return left[: 2 * m]
    if source == WRITERS[1]:
        return right[: 2 * m]
    return np.r_[left[:m], right[:m]]


def spec(a):
    all_groups = split(a.root, "auxiliary")
    names = origin(a.root, a.corpus)
    selected = []
    for i, (label, rows) in enumerate(all_groups):
        take = matched(names[rows], a.writer, [a.partition, i])
        selected.append((label, np.sort(rows[take])))
    all_ids = np.sort(np.concatenate([v for _, v in all_groups]))
    rows, site, r, tr, va = partitions(selected)
    if a.writer in WRITERS and not np.all(names[rows] == a.writer):
        raise ValueError("unseen writer included")
    return all_groups, selected, all_ids, rows, site, r, tr, va


def observations(a):
    if a.initial:
        raise ValueError("this experiment requires a fresh model")
    all_groups, used, all_ids, rows, site, r, tr, va = spec(a)
    assignments, responses = trials(a.trials, all_ids, rows)
    scores = labels(assignments, responses, r)
    del assignments, responses
    t = torch.as_tensor(scores, device=a.device)
    j = torch.as_tensor(tr, device=a.device)
    x, _, _, _ = paired_targets(
        t, torch.as_tensor(site, device=a.device), j, count=a.count, penalty=0.45
    )
    y = x.cpu().numpy()
    del x, t, scores
    if not np.isfinite(y).all():
        raise ValueError("training targets degenerate")
    token = digest(a.data / "tokenizer.json")
    vocab = read_tokenizer(a.data / "tokenizer.json").get_vocab_size()
    docs = []
    for (name, selected), (cohort, expected) in zip(used, all_groups, strict=True):
        if name != cohort:
            raise ValueError("different population")
        raw, idx = Histories.load(a.data / "auxiliary" / name, token, "auxiliary")
        order = np.argsort(idx)
        np.testing.assert_array_equal(idx[order], expected)
        ix = order[np.searchsorted(expected, selected)]
        np.testing.assert_array_equal(idx[ix], selected)
        docs.append(raw.subset(ix))
    info = {
        "tokenizer": token,
        "trials": digest(a.trials),
        "vocab": vocab,
        "contexts": len(used),
        "train_sha": people(rows[tr]),
        "valid_sha": people(rows[va]),
        "ref_sha": people(rows[r]),
        "reference": len(r),
        "training": len(tr),
        "valid": len(va),
        "historical": people(rows),
        "supervision": a.writer,
    }
    return info, combine(docs), tr, va, y, site
