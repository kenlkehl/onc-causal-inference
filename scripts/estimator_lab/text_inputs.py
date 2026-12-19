"""Learn a generic vocabulary on auxiliary patients and transform dated notes.

The extraction paths read patient identifiers for alignment only. They
cannot see a treatment, outcome, disease-feature list or structured table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

from oci.estimator_lab.tokens import BINS, Vocabulary, tokenize

from .history import CHECK, DEVELOP, cohorts


def read_records(directory, name, patient_ids, select):
    lookup = {int(patient_ids[j].split(":")[1]): int(j) for j in select}
    if len(lookup) != len(select) or any(patient_ids[j].split(":")[0] != name for j in select):
        raise ValueError("inconsistent patient identifiers")
    for file in sorted((directory / name / "records").glob("*.parquet")):
        table = pq.ParquetFile(file).read(columns=["patient_id", "notes"], use_threads=False)
        ids = table["patient_id"].to_numpy()
        idx = [i for i, k in enumerate(ids) if int(k) in lookup]
        if idx:
            for row in table.take(idx).to_pylist():
                yield lookup.pop(row["patient_id"]), row["notes"]
    if lookup:
        raise ValueError(f"missing {len(lookup)} histories from {name}")


@njit(cache=True)
def _observe(w, keys, values, ptr, side, marker, seen, doc, counts, pair, num, theme):
    for i in range(len(side)):
        b = side[i]
        for k in range(ptr[i, 0], ptr[i + 1, 0]):
            j = w[k]
            if seen[j, b] != marker:
                seen[j, b] = marker
                if seen[j, 1 - b] == marker:
                    pair[j] += 1.0
                else:
                    doc[j] += 1.0
            counts[j] += 1.0
        for k in range(ptr[i, 1], ptr[i + 1, 1]):
            j = keys[k]
            if seen[j, 2] != marker:
                seen[j, 2] = marker
                num[j] += 1.0
                theme[j, 0] += values[k]
                theme[j, 1] += values[k] ** 2


def learn(corp, ids, train, *, words=6144, anchors=384, recent=1024, sample=400):
    """Rank prevalence and reproducibility within source cohorts.

    Include both common terms and unusual terms repeated within a record.
    Favor numeric contexts that differ between patients.
    """
    rng = np.random.default_rng(519246)
    started = time.monotonic()
    seen = np.full((BINS, 3), -1, np.int32)
    word_scores = np.zeros((3, BINS))
    num_scores = np.zeros(BINS)
    doc, counts, pair, num = np.zeros((4, BINS))
    theme = np.zeros((BINS, 2))
    for name, select in train.items():
        for array in [doc, counts, pair, num, theme]:
            array.fill(0.0)
        n = min(sample, len(select))
        for idx, notes in read_records(corp, name, ids, rng.choice(select, n, replace=False)):
            data, _ = tokenize(notes)
            side = rng.permutation(len(notes)) % 2
            _observe(*data, side, idx, seen, doc, counts, pair, num, theme)
        used = np.flatnonzero(doc > 0)
        pre = doc[used] / n
        repeat = pair[used] / (doc[used] + 3.0)
        both = pair[used] / n
        # Difference from independent occurrences in each half.
        excess = np.maximum(0.0, both - (0.5 * (pre + both)) ** 2)
        word_scores[0, used] += excess
        word_scores[1, used] += repeat
        word_scores[2, used] += np.log1p(counts[used] / n)
        used = np.flatnonzero(num > 1)
        sd = np.sqrt(
            np.maximum(theme[used, 1] / num[used] - (theme[used, 0] / num[used]) ** 2, 0.0)
        )
        num_scores[used] += (1.0 - np.exp(-20.0 * sd)) * (num[used] / n) ** 0.7
        print("fit", name, n, round(time.monotonic() - started, 1), flush=True)
    candidates = []
    available = np.ones(BINS, bool)
    for score, count in zip(
        word_scores, [words // 2, words // 4, words - 3 * (words // 4)], strict=True
    ):
        sel = np.flatnonzero(available & (score > 0.0))
        top = sel[np.argsort(-score[sel], kind="stable")[:count]]
        available[top] = False
        candidates.extend(top)
    a = np.flatnonzero(num_scores > 0.0)
    anchors_out = a[np.argsort(-num_scores[a], kind="stable")[:anchors]]
    if len(candidates) < words or len(anchors_out) < anchors:
        raise ValueError("insufficient vocabulary support")
    # Mix high-frequency and consistently repeated terms for recency.
    times = word_scores[0, candidates] + 0.045 * word_scores[2, candidates]
    selected = np.array(candidates)[np.argsort(-times, kind="stable")]
    return Vocabulary(selected, anchors_out, recent)


def prepare(root, corp, out, part, parts):
    meta, ix, keep, groups = cohorts(root)
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    if len(ids) != len(ix) or len(set(ids)) != len(ids):
        raise ValueError("bad patient index")
    aux = {meta["cohorts"][i]["cohort"]: np.flatnonzero(ix == i) for i in np.unique(ix[keep])}
    out.mkdir(exist_ok=True, parents=True)
    path = out / "vocab.npz"
    if part < 0:
        vocab = learn(corp, ids, aux)
        vocab.save(path)
        return
    vocab = Vocabulary.load(path)
    started = time.monotonic()
    items = list(aux.items()) + [(c, groups[c]) for c in DEVELOP + CHECK]
    for name, select in items[part::parts]:
        data = out / (name + ".npy")
        if data.exists():
            raise FileExistsError(data)
        k = 3 if name in aux else 1
        X = np.empty((len(select), k, vocab.dimension), np.float16)
        if not np.all(ix[select] == ix[select[0]]) or not np.all(np.diff(select) == 1):
            raise ValueError("cohort permutation")
        for idx, notes in read_records(corp, name, ids, select):
            rng = np.random.default_rng([4238, idx]) if k == 3 else None
            X[idx - select[0]] = vocab.transform(notes, rng)
        if np.isinf(X).any():
            raise ValueError("nonfinite features")
        tmp = data.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, X)
        tmp.replace(data)
        print("extracted", name, len(select), round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, help="use -1 for vocabulary and 0 .. parts-1 for extraction")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corp", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/lex"))
    p.add_argument("--parts", type=int, default=2)
    a = p.parse_args()
    prepare(a.root, a.corp, a.out, a.part, a.parts)
