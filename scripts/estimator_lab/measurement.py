"""Exact distributions for a confounding and measurement-error diagnostic.

No patients, fitted estimator or training prior are used. Each noisy sign
summarizes a different observation of one pretreatment state. Equality of
the factual distribution in two worlds witnesses nonidentification.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binom


def experiment(mentions, error, *, selection=0.25, risk=0.15, copy=0.0):
    """Compute the full count-by-arm-by-outcome law in a latent null world.

    With probability copy all observations duplicate the first. Otherwise
    observations are conditionally independent. Their source is hidden.
    """
    if (
        not isinstance(mentions, int)
        or mentions < 1
        or not 0 <= error <= 0.5
        or not 0 <= copy <= 1
        or not abs(selection) < 0.5
        or not abs(risk) <= 0.5
    ):
        raise ValueError("invalid experiment")
    latent = np.array([-1.0, 1.0])
    assignment = 0.5 + selection * latent
    level = 0.5 + risk * latent
    p = np.array([error, 1.0 - error])
    seen = binom.pmf(np.arange(mentions + 1)[:, None], mentions, p[None, :])
    shared = np.zeros_like(seen)
    shared[0] = 1.0 - p
    shared[-1] = p
    measurement = ((1 - copy) * seen + copy * shared) * 0.5
    use = measurement.sum(1) > 0
    measurement = measurement[use]
    assignment = np.column_stack([1.0 - assignment, assignment])
    observed = np.column_stack([1.0 - level, level])
    factual = np.einsum("rz,za,zy->ray", measurement, assignment, observed)
    prevalence = factual.sum((1, 2))
    treated = factual.sum(2) / prevalence[:, None]
    means = factual[:, :, 1] / factual.sum(2)
    # A second world draws the count first, treatment as a function of
    # count, then independent response noise for each potential outcome.
    independent = (
        prevalence[:, None, None] * treated[:, :, None] * np.stack([1.0 - means, means], axis=2)
    )
    np.testing.assert_allclose(independent, factual, atol=1.0e-13, rtol=1.0e-12)
    truth = (measurement @ level) / prevalence
    signal = means[:, 1] - means[:, 0]
    posterior = measurement @ latent / prevalence
    closed = 4 * selection * risk * (1 - posterior**2) / (1 - 4 * selection**2 * posterior**2)
    np.testing.assert_allclose(closed, signal, atol=1.0e-10)
    ate = prevalence @ signal
    return {
        "mentions": mentions,
        "error": error,
        "selection": selection,
        "risk": risk,
        "copy": copy,
        "apparent_ate": ate,
        "spurious_sd": np.sqrt(prevalence @ ((signal - ate) ** 2)),
        "cate_error": np.sqrt(prevalence @ (signal**2)),
        "arm_error": np.sqrt(prevalence @ np.mean((means - truth[:, None]) ** 2, 1)),
        "posterior_error": prevalence @ ((1.0 - abs(posterior)) / 2.0),
        "worst_case_ate_floor": abs(ate) * 0.5,
    }


def run(path):
    with path.open("x", newline="") as f:
        writer = None
        for error in (0.0, 0.05, 0.10, 0.20, 0.50):
            for n in (1, 2, 3, 5, 10):
                for copy in (0.0, 0.5, 1.0):
                    row = experiment(n, error, copy=copy)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    run(p.parse_args().path)
