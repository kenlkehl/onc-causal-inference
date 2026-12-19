"""Supplement to the indirect-clue test for numeric writer instructions.

The predeclared parser rejects an internal full stop even when it is a
decimal point. This entry point preserves decimal points in both polarities.
The input to the original scrubber remains the literal normalized phrase.
It never reads an assignment, an outcome or patient measurement labels.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator

from .chart_inputs import encode, read_records, records
from .residual_notes import phrases, scrub


def numeric_terms(features):
    terms = []
    numeric = False
    for feature in features:
        definition = feature["definition"]
        if not re.search(r"(?<=\d)\.(?=\d)", definition):
            terms.extend(phrases([feature]))
            continue
        numeric = True
        values = definition.removeprefix("1 = ").split(" 0 = ")
        if not definition.startswith("1 = ") or len(values) != 2:
            raise ValueError("unknown form")
        for raw in values:
            s = " ".join(raw.lower().rstrip(".").split())
            if len(s) < 6 or "." in re.sub(r"(?<=\d)\.(?=\d)", "", s):
                raise ValueError("unexpected rendering")
            terms.append(s)
    if not terms or len(terms) != len(set(terms)):
        raise ValueError("ambiguous description")
    return tuple(terms), numeric


def process(a):
    digest = hashlib.sha256((a.bundle / "model.json").read_bytes()).hexdigest()
    if digest != a.frozen:
        raise ValueError("unexpected reader")
    key, ids = records(a.root, a.group)
    file = a.out / key / "indirect.npz"
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError(file)
    design = (a.design / key / "cohort.json").read_bytes()
    terms, numeric = numeric_terms(json.loads(design)["disease_features"])
    if not numeric:
        raise ValueError("use chart_inputs for ordinary instructions")
    lookup = json.loads((a.root / "train" / "patient_ids.json").read_text())
    notes = {}
    for j, group in read_records(a.corpus, key, lookup, ids):
        notes[j] = scrub(group, terms)[0]
    histories = [notes[j] for j in ids]
    active = Estimator.load(a.bundle, device="cpu").with_local_vocabulary()
    data, stats = encode(active, histories, "indirect")
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez_compressed(f, rows=ids, **data)
    tmp.replace(file)
    info = {
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "bundle_sha256": digest,
        "stats": stats,
        "mode": "indirect",
        "auxiliary": "indirect",
        "short": False,
        "language_model": False,
        "language_settings": None,
        "expanded": False,
        "threshold": 0.34,
        "decimal_parser_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "writer_sheet_sha256": hashlib.sha256(design).hexdigest(),
    }
    file.with_suffix(".json").write_text(json.dumps(info, sort_keys=True) + "\n")
    print(key, stats, info["decimal_parser_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("group", type=int)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/confirm_features"))
    process(p.parse_args())
