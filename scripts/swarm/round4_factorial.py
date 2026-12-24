"""Public component experiment on simulated, pre-embedded sentences.

This isolates two supervised candidates. It bypasses the encoder, selection
between candidates, and downstream effect gates. Never use these data as a
blind comparison. All conditions see identical training and evaluation rows.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.round3_components import SentenceSetSplit

REGIMES = ("interaction", "additive", "interaction_null", "interaction_weak")
DRAWS = range(5)


def sample(regime, draw, n=320, m=200):
    """One direction per sentence. There is one signal and three distractors."""
    if regime not in REGIMES:
        raise ValueError(regime)
    rng = np.random.default_rng([864211, draw])
    x = rng.standard_normal((n + m, 3))
    z = rng.integers(2, size=n + m)
    sign = 2 * z - 1
    signal = sign if regime == "additive" else x[:, 0] * sign
    # Informative treatment and outcome residuals share the same latent
    # direction, recoverable from the observed sentence set and manual X.
    e = 0.08 + 0.84 * expit(1.6 * signal + 0.3 * x[:, 1])
    a = rng.binomial(1, e[:n])
    tau = {
        "interaction": 2.0,
        "additive": 2.0,
        "interaction_null": 0.0,
        "interaction_weak": 0.15,
    }[regime] * signal
    midpoint = 1.4 * signal + 0.4 * x[:, 2]
    y = midpoint[:n] + (a - 0.5) * tau[:n] + rng.standard_normal(n)
    ids = tuple(
        (int(token), *sorted(rng.choice(np.arange(2, 34), 3, replace=False).tolist()))
        for token in z
    )
    # Fixed vocabulary. Neither sentence vectors nor IDs are fitted on evaluation rows.
    sent = SentenceSetSplit(np.eye(34), ids, ((),) * (n + m), n + m, 34, True)
    bundle = u._BlockBundle({"manual": x}, {"manual": ["v0", "v1", "v2"]}, ("manual",))
    inputs = [
        (bundle.slice_rows(ix), sent.slice_rows(ix))
        for ix in (np.arange(n), n + np.arange(m))
    ]
    return inputs, a, y, e[n:], tau[n:]


def experiment(regime, draw):
    ((train, st), (test, sv)), a, y, e, tau = sample(regime, draw)
    folds = u._swap_symmetric_folds(a, 3, seed=draw + 319)
    for center in (False, True):
        preds = u._fit_propensity_models_set(
            train,
            test,
            None,
            a,
            y,
            folds,
            mode="full",
            is_refit=True,
            seed=draw,
            v33_deep=True,
            enable_d5_lgb=True,
            sent_tr=st,
            sent_va=sv,
            use_centered_tensor=center,
        )
        ep = preds["e_mkl_tensor"][0]
        for signed in (False, True):
            arms = u._fit_pooled_s_outcome_candidates(
                train,
                test,
                None,
                a,
                y,
                folds,
                is_binary=False,
                is_refit=True,
                seed=draw,
                sent_sub=st,
                sent_va=sv,
                use_centered_tensor=center,
                use_mkl_signed_interactions=signed,
            )
            mu0, mu1 = (p["m_mkl_tensor_pool"][0] for p in arms)
            err = mu1 - mu0 - tau
            if not (np.isfinite(err).all() and np.isfinite(ep).all()):
                raise ValueError("Non-finite component prediction")
            yield {
                "regime": regime,
                "draw": draw,
                "center": center,
                "signed": signed,
                "propensity_rmse": float(np.sqrt(np.mean((ep - e) ** 2))),
                "pehe": float(np.sqrt(np.mean(err**2))),
                "centered_pehe": float(np.std(err)),
                "effect_sd": float(np.std(mu1 - mu0)),
                "truth_sd": float(np.std(tau)),
            }


def main(dest):
    rows = [r for regime in REGIMES for draw in DRAWS for r in experiment(regime, draw)]
    with dest.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
