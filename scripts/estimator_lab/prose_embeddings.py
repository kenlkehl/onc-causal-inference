"""Cache frozen embeddings for independent evaluation strings.
The strings are encoded separately without any membership information.
No new sentences or frequencies enter estimation of context parameters.
"""

import argparse
from pathlib import Path

import numpy as np

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.language import SentenceEncoder

from .oblique import sentences


def run(args):
    words = set()
    for s in sentences().ravel():
        terms = clauses([{"text": str(s) + ".", "day_from_index": -3}])
        if len(terms) != 1:
            raise ValueError("inconsistent phrases")
        words.update(terms)
    if len(words) != sentences().size:
        raise ValueError("duplicated text")
    vocab = sorted(words)
    model = SentenceEncoder(args.path, device=args.device, batch_size=args.batch)
    z = model(vocab)
    print(z.shape, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        np.savez(f, text=vocab, values=z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=64)
    run(parser.parse_args())
