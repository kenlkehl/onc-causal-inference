"""Check memory and timing for one full 500-coordinate product calculation."""

import argparse
from time import monotonic

import numpy as np
import torch

from oci.representation_lab.trial_products import Dictionary


def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.11)
    rng = np.random.default_rng(9274)
    n = 20480
    x = rng.uniform(-1, 1, size=(n, args.p))
    x[:, :4] = rng.choice([-1.0, 1.0], size=(n, 4))
    q = rng.uniform(-1, 1, size=(3072, args.p))
    truth = 0.045 * x[:, 0] * x[:, 1] * x[:, 3] + 0.03
    r = np.where(rng.random(n) < 0.5 * (1 + truth), 1.0, -1.0)
    answers = []
    for dtype in (torch.float32, torch.float64) if args.compare else (torch.float32,):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        d = Dictionary(x, device="cuda", dtype=dtype, chunk=512)
        torch.cuda.synchronize()
        fit = monotonic()
        for _ in range(3):
            b = d.regress(r)
            pred = d.predict(b, q)
        torch.cuda.synchronize()
        elapsed = monotonic() - fit
        if not np.isfinite(pred).all():
            raise ArithmeticError("invalid product scores")
        print(
            dtype,
            d.counts,
            "seconds to prepare",
            fit - start,
            "seconds per repeated study",
            elapsed / 3,
            "maximum allocated MiB",
            torch.cuda.max_memory_allocated() / 1024**2,
            "mass",
            b.mass,
            flush=True,
        )
        answers.append(pred)
        del d, b
    if args.compare:
        print("maximum absolute difference", np.max(abs(answers[0] - answers[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, choices=(216, 500), default=500)
    parser.add_argument("--compare", action="store_true")
    main(parser.parse_args())
