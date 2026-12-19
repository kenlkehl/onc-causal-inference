"""Development test. Repeat the frozen sentence embedding with a second scale.

Regenerate only the embeddings. Hold clause selection, context boundaries,
records and the English polarity prompts fixed. No outcome data.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.language import SentenceEncoder
from oci.estimator_lab.meaning import anchors

from .language_shift import SELECTED


def run(a):
    start = time.monotonic()
    encoder = SentenceEncoder(a.model, device=a.device, batch_size=a.batch)
    a.out.mkdir(exist_ok=False, parents=True)
    np.save(a.out / "polarity.npy", encoder(anchors()))
    for key in SELECTED:
        sub = a.source / key
        dst = a.out / key
        dst.mkdir()
        texts = json.loads((sub / "sentences.json").read_text())
        # No chart labels and no patient identifiers in this embedding pass.
        z = encoder(texts)
        for f in sub.glob("*.npz"):
            shutil.copyfile(f, dst / f.name)
        np.save(dst / "embeddings.npy", z)
        print(key, z.shape, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--source", type=Path, default=Path("lab/clauses"))
    p.add_argument("--batch", type=int, default=48)
    run(p.parse_args())
