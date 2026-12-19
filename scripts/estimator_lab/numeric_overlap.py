"""How often does a NumKM slot have to represent several different things?

These diagnostics read notes and an auxiliary measurement classifier. They never
affect the predictions. The reconstructed matrix is checked against the features
actually passed to the study algorithm.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.longitudinal import note_numbers
from oci.representation_lab import pairing
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .match_read import load
from .pfn_numkm import align, exact_panel, matrix
from .raw_histories import split


def extremes(cell, value, size):
    lo = np.full(size, np.inf)
    hi = np.full(size, -np.inf)
    np.maximum.at(hi, cell, value)
    np.minimum.at(lo, cell, value)
    return lo, hi


def slots(cell, priority, day, value, label, size):
    """Aggregate within patient and cluster. -1 indicates untagged."""
    inputs = (cell, priority, day, value, label)
    if (
        size < 1
        or cell.dtype.kind not in "iu"
        or label.dtype.kind != "i"
        or any(x.shape != (len(cell),) or not np.isfinite(x).all() for x in inputs)
        or (cell < 0).any()
        or (cell >= size).any()
        or (label < -1).any()
    ):
        raise ValueError("malformed or out of range mentions")
    count = np.bincount(cell, minlength=size)
    peak = np.full(size, -np.inf, dtype=priority.dtype)
    np.maximum.at(peak, cell, priority)
    win = priority >= peak[cell] - 1.0e-6
    winners = cell[win]
    n_win = np.bincount(winners, minlength=size)
    x = np.bincount(winners, weights=value[win], minlength=size) / np.maximum(n_win, 1)
    x[count == 0] = np.nan
    known = label >= 0
    tagged = np.bincount(cell[known], minlength=size)
    seen = np.bincount(cell[win & known], minlength=size)
    v0, v1 = extremes(cell, value, size)
    d0, d1 = extremes(cell, day, size)
    _, latest = extremes(winners, day[win], size)
    l0, l1 = extremes(cell[known], label[known], size)
    w0, w1 = extremes(winners, value[win], size)
    # Count cells, not adjacent pairs. A day may have multiple measurements.
    ix = np.lexsort((day, cell))
    i, j = ix[1:], ix[:-1]
    clash = (cell[i] == cell[j]) & (day[i] == day[j]) & (value[i] != value[j])
    return x.astype(np.float32), {
        "slots": size,
        "accepted": len(cell),
        "accepted_tagged": int(known.sum()),
        "filled": int((count > 0).sum()),
        "repeated": int((count > 1).sum()),
        "several_days": int((d1 > d0).sum()),
        "several_values": int((v1 > v0).sum()),
        "same_day_different_values": len(np.unique(cell[i[clash]])),
        "older_than_latest_day": int((d1 > latest).sum()),
        "ties": int((n_win > 1).sum()),
        "ties_different_values": int((w1 > w0).sum()),
        "tagged": int((tagged > 0).sum()),
        "tagged_multiple": int((tagged > 1).sum()),
        "distinct_tags": int((l1 > l0).sum()),
        "tagged_with_no_tag_winning": int(((tagged > 0) & (seen == 0)).sum()),
    }


def verified_counts(cell, day, value, score, tag, size, columns, names):
    """Only mentions with a unique matching date/value/channel are tagged here."""
    known = tag >= 0
    n = size // columns
    count = len(names)
    if size != n * columns or not count or (tag >= count).any():
        raise ValueError("classification outside the measurement panel")

    def present(ix):
        a = np.zeros((size, count), dtype=np.bool_)
        a[cell[ix], tag[ix]] = True
        return a

    scores = np.full(size, -np.inf, dtype=score.dtype)
    np.maximum.at(scores, cell, score)
    winner = known & (score >= scores[cell] - 1.0e-6)
    seen = present(known)
    win = present(winner)
    result = {
        "verified": int(seen.any(1).sum()),
        "several_verified": int((seen.sum(1) > 1).sum()),
    }
    low, high = extremes(cell[known], value[known], size)
    result["several_verified_vary"] = int(((seen.sum(1) > 1) & (high > low)).sum())
    # At most one count per patient and channel even if several slots
    # contain a mention of the same lab. A tied winner gets full credit.
    people = seen.reshape(n, columns, count).any(1)
    kept = win.reshape(n, columns, count).any(1)
    result.update(eligible=int(people.sum()), represented=int(kept.sum()))
    p = (cell // columns) * count + tag
    _, last = extremes(p[known], day[known], n * count)
    _, found = extremes(p[winner], day[winner], n * count)
    result["last_present"] = int((np.isfinite(last) & (last == found)).sum())
    # Co-occurrence counts provide examples, never terms for the estimator.
    reduced = seen[seen.any(1)].astype(np.float32)
    gram = reduced.T @ reduced
    for a, b in zip(*np.where(np.triu(gram, k=1) > 0), strict=True):
        result["pair " + names[a] + " & " + names[b]] = int(gram[a, b])
    return result


@torch.no_grad()
def project(
    store, rows, net, reference, n=4096, k=128, tau=0.70, chunk=65536, block=256
):
    """Match the production dimensions and reduction order."""
    device = next(net.parameters()).device
    order = align(store.rows, rows)
    offsets = store.mention_ptr[store.patient]
    pool, weights = note_numbers._keyed_anchor_pool(
        store.anchors, offsets, order[:n], store.keys, 8192, device
    )
    centers = note_numbers._fit_spherical_kmeans(pool, k, weights=weights, n_iter=12)
    if len(centers) != k:
        raise ValueError("this analysis requires all centroids")
    tagging = pairing.predict(net, store, min_probability=0.8)
    labels = np.full(len(store.values), -1, dtype=np.int32)
    labels[tagging.index] = tagging.records.channel
    _, days, _ = pairing.mentions(store)
    matched = pairing.match(store, reference, rows, net.channels)
    certain = np.where(
        (labels >= 0) & (matched == (1 << (labels.astype("int64") + 1))), labels, -1
    )

    def panel(indices):
        data = []
        totals = {}
        for start in range(0, len(indices), block):
            chosen = indices[start : start + block]
            mentions = note_numbers._ragged_rows(offsets, chosen)
            owners = np.repeat(np.arange(len(chosen)), np.diff(offsets)[chosen])
            cells = np.full(len(mentions), -1, np.int64)
            score = np.zeros(len(mentions), np.float32)
            anchors = torch.as_tensor(
                store.anchors[mentions], device=device, dtype=torch.float32
            )
            position = torch.as_tensor(
                store.pos[mentions], device=device, dtype=torch.float32
            )
            for j in range(0, len(mentions), chunk):
                block_ix = slice(j, j + chunk)
                sim, col = (anchors[block_ix] @ centers.T).max(1)
                take = sim >= tau
                score[block_ix] = (sim + 0.15 * position[block_ix]).cpu().numpy()
                cells[block_ix] = torch.where(take, col, -1).cpu().numpy()
            keep = cells >= 0
            hit = mentions[keep]
            x, counts = slots(
                owners[keep] * k + cells[keep],
                score[keep],
                days[hit],
                store.values[hit],
                labels[hit],
                len(chosen) * k,
            )
            counts.update(
                verified_counts(
                    owners[keep] * k + cells[keep],
                    days[hit],
                    store.values[hit],
                    score[keep],
                    certain[hit],
                    len(chosen) * k,
                    k,
                    net.channels,
                )
            )
            blind = (
                note_numbers._project_mentions_to_matrix(
                    anchors,
                    torch.as_tensor(
                        store.values[mentions], device=device, dtype=torch.float32
                    ),
                    torch.as_tensor(owners, device=device),
                    position,
                    len(chosen),
                    centers,
                    tau=tau,
                    chunk_mentions=chunk,
                )
                .cpu()
                .numpy()
                .ravel()
            )
            mismatch = ~np.isclose(x, blind, atol=1.0e-4, rtol=1.0e-5, equal_nan=True)
            if mismatch.any():
                for ci in np.flatnonzero(mismatch)[:5]:
                    which = owners * k + cells == ci
                    print(
                        "reconstruction",
                        int(ci),
                        x[ci],
                        blind[ci],
                        score[which],
                        store.values[mentions[which]],
                        flush=True,
                    )
                raise ValueError("projection differed before scaling")
            counts.update(
                mentions=len(mentions),
                tagged_mentions=int((labels[mentions] >= 0).sum()),
            )
            for name, val in counts.items():
                totals[name] = totals.get(name, 0) + val
            data.append(x.reshape(-1, k))
        return torch.as_tensor(np.vstack(data), device=device), totals

    c, a = panel(order[:n])
    q, b = panel(order[n:])
    columns = torch.argsort(torch.isfinite(c).sum(0), descending=True, stable=True)
    scored = note_numbers.apply_context_robust_scaling(c[:, columns], q[:, columns])
    return torch.cat(scored).cpu().numpy(), {"context": a, "query": b}


def differences(x, other):
    """Independently refitted GPU centroids can differ around ties."""
    if x.shape != other.shape or np.isinf(x).any() or np.isinf(other).any():
        raise ValueError("incompatible estimates")
    finite = np.isfinite(x) & np.isfinite(other)
    error = np.abs(x[finite] - other[finite])
    different = ~np.isclose(x, other, atol=1.0e-4, rtol=1.0e-5, equal_nan=True)
    return {
        "cells": int(x.size),
        "changed": int(different.sum()),
        "changed_rows": int(different.any(1).sum()),
        "missing_change": int((np.isfinite(x) != np.isfinite(other)).sum()),
        "max": float(error.max(initial=0)),
    }


def main():
    p = argparse.ArgumentParser()
    work = Path("lab/reader_work")
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--target", type=Path, default=work / "numkm")
    p.add_argument("--tagger", type=Path, default=work / "matched/tagger.pt")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--device", default="cuda")
    p.set_defaults(block=64, group="develop")
    a = p.parse_args()
    torch.set_num_threads(1)
    net, _ = load(a.tagger, a.device)
    panels = split(a.root, a.group)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        name, rows = panels[i]
        store, source = exact_panel(a, name, rows)
        source_file = a.series / (name + ".npz")
        reference = Records.load(source_file, rows)
        x, results = project(store, rows, net, reference)
        path = a.target / (name + ".npz")
        with np.load(path, allow_pickle=False) as f:
            if json.loads(str(f["source"])) != source:
                raise ValueError("different cache")
            np.testing.assert_array_equal(f["rows"], rows)
            ref = f["numkm"]
        repeat = matrix(store, rows, 4096, a.device)
        comparison = {
            "replay_archive": differences(x, ref),
            "replay_fresh": differences(x, repeat),
            "fresh_archive": differences(repeat, ref),
        }
        obj = dict(
            **results,
            chart=name,
            comparison=comparison,
            source=digest(source_file),
            reference=digest(path),
            tagger=digest(a.tagger),
            code=digest(Path(__file__)),
        )
        (a.out / (name + ".json")).write_text(
            json.dumps(obj, sort_keys=True, indent=2) + "\n"
        )
        print(name, comparison, flush=True)
        del store


if __name__ == "__main__":
    main()
