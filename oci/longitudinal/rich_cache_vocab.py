"""Reusable Stream C vocabularies, counted by patient and isolated by split.

The optional CPU pass reads only the observed notes. Per-cohort intermediate
counts allow restart after interruption. The final JSON can be moved with the
corpus to an embedding worker. Order is identical to a serial cache build.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import heapq
import json
from multiprocessing import get_context
from pathlib import Path
import time

from .rich_cache_io import verify_shards
from .rich_cache import DEFAULT_LEXICAL_VOCAB, _cohort_split, _corpus_cohorts, _note_ngram_counts


def vocab_identity(corpus: Path, cohorts: list[str], max_terms: int) -> dict:
    return dict(schema="clinical_ngrams_v1", cohorts=cohorts, max_terms=max_terms,
                manifest_sha256=hashlib.sha256((corpus / "manifest.json").read_bytes()).hexdigest())


def _checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _count_cohort(job):
    import pyarrow as pa
    import pyarrow.parquet as pq

    corpus, qid, root = job
    identity = vocab_identity(corpus, [qid], 0)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    counts = root / f"{key}.parquet"
    sidecar = root / f"{key}.json"
    if sidecar.exists() and counts.exists():
        rec = json.loads(sidecar.read_text())
        if rec["identity"] == identity and rec["sha256"] == _checksum(counts):
            return counts
    manifest = json.loads((corpus / "manifest.json").read_text())
    parts = verify_shards(corpus, qid, manifest, "records")
    # Count document frequency over patients. Never join terms over note boundaries.
    df = Counter()
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(columns=["notes"], batch_size=128, use_threads=False):
            for patient in batch.to_pylist():
                terms = set()
                for cnt in _note_ngram_counts(patient["notes"] or ()):
                    terms.update(cnt)
                df.update(terms)
    tmp = counts.with_suffix(".writing")
    table = pa.table({"term": pa.array(df.keys(), type=pa.string()),
                      "df": pa.array(df.values(), type=pa.int64())})
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(counts)
    _save(sidecar, dict(identity=identity, sha256=_checksum(counts)))
    return counts


def _merge(records, max_terms):
    import pyarrow.parquet as pq

    total = Counter()
    for path in records:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, use_threads=False):
            total.update(dict(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)))
    return heapq.nsmallest(max_terms, (t for t, d in total.items() if d >= 2), key=lambda t: (-total[t], t))


def load_vocabulary(path, split, corpus, cohorts, max_terms):
    entry = json.loads(Path(path).read_text(encoding="utf-8"))["splits"][split]
    if entry["identity"] != vocab_identity(corpus, cohorts, max_terms):
        raise ValueError(f"Vocabulary for {split} came from a different corpus, split or vocabulary cap")
    vocab = entry["vocabulary"]
    if entry["sha256"] != hashlib.sha256(json.dumps(vocab).encode()).hexdigest():
        raise ValueError(f"Damaged vocabulary for {split}")
    return vocab


def prepare(corpus: Path, output: Path, *, workers=1, monitor_fraction=.1, monitor_cohorts=None,
            max_terms=DEFAULT_LEXICAL_VOCAB):
    if workers < 1 or max_terms < 0 or not (0 <= monitor_fraction <= 1):
        raise ValueError("Invalid worker count, vocabulary size or monitor fraction")
    _, entries = _corpus_cohorts(corpus)
    start = time.monotonic()
    root = output.parent / (output.name + ".counts")
    root.mkdir(exist_ok=True, parents=True)
    by_split = {}
    for entry in entries:
        qid = str(entry["cohort"])
        split = _cohort_split(qid, monitor_fraction, monitor_cohorts)
        by_split.setdefault(split, []).append(qid)
    jobs = [(corpus, str(e["cohort"]), root) for e in sorted(entries, key=lambda e: -int(e.get("kept", 0)))]
    if workers == 1:
        paths = {q: _count_cohort((c, q, r)) for c, q, r in jobs}
    else:
        from concurrent.futures import as_completed
        paths = {}
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(_count_cohort, job): job[1] for job in jobs}
            for future in as_completed(futures):
                qid = futures[future]
                paths[qid] = future.result()
                print(f"{len(paths)}/{len(jobs)} {qid} at {time.monotonic()-start:.1f}s", flush=True)
    splits = {}
    for split, cohorts in by_split.items():
        vocab = _merge((paths[q] for q in cohorts), max_terms)
        splits[split] = dict(identity=vocab_identity(corpus, cohorts, max_terms), vocabulary=vocab,
                             sha256=hashlib.sha256(json.dumps(vocab).encode()).hexdigest())
        print(f"{split} {len(cohorts)} cohorts {len(vocab)} terms", flush=True)
    _save(output, {"splits": splits})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", default=1, type=int)
    p.add_argument("--monitor-fraction", default=.1, type=float)
    p.add_argument("--monitor-cohorts", type=lambda s: [c.strip() for c in s.split(",") if c.strip()])
    p.add_argument("--max-terms", default=DEFAULT_LEXICAL_VOCAB, type=int)
    prepare(**vars(p.parse_args()))
