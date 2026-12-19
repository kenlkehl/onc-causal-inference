"""Target treatment-arm averages in the study population.

Contrast the prior pair adjustment, balance on jointly associated features
with that regression fixed, and use of new features in the fits themselves.
No outcome in a held fold can change the basis searched for that fold.
"""

from dataclasses import replace

import numpy as np
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.censor import conditional
from oci.estimator_lab.joint import Options, mean_prediction
from oci.estimator_lab.orthogonal import regress
from oci.estimator_lab.pseudo import working_response

from . import balancing, common_product

VARIANTS = ("pair", "balance_more", "refit", "refit_more")


def _regression(lib, sub, y, held):
    p = regress(lib.terms, sub.a, lib.prior, group=lib.block).clip(0.035, 0.965)
    cfg = Options(
        nonlinear=sub.outcome != "continuous",
        effect_odds=0.35,
        prior_precision=18,
        sweeps=3,
        effects=8,
    )
    mu = mean_prediction(lib, sub.a, y, cfg)
    return balancing.Fold(held, mu, p, balancing.attributes(lib, sub.a, y, mu, p))


def compare(study, train, held, *, device="cpu"):
    """Cross-fit two regressions and compare two balance bases for each."""
    sub = study.split(train, held)
    y, _ = working_response(sub)
    lib = make_library(sub, y, order=2, limit=24)
    pair = _regression(lib, sub, y, held)
    new = common_product.screen(sub.x, sub.query, sub.a, y, device=device)
    extra = common_product.priority(new, len(train))
    refit = _regression(common_product.enrich(lib, new), sub, y, held)

    def augmented(fold):
        return replace(fold, features=np.column_stack((fold.features, extra)))

    return {
        "pair": pair,
        "balance_more": augmented(pair),
        "refit": refit,
        "refit_more": augmented(refit),
    }


def estimate(study, *, device="cpu"):
    """Every variant sees the same factual responses, support and held folds."""
    if min(np.bincount(study.a.astype(int))) < 6:
        raise ValueError("need six observations per arm to cross-fit")
    if study.outcome == "rmst":
        follow = conditional(study)
        if not all(follow.support):
            raise ValueError("unsupported horizon")
        signal = follow.signal
        seed = 207734
    else:
        signal = study.y
        seed = 5012
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    fits = {
        key: balancing.Estimate({}, {}, np.zeros((study.n, 2)), signal * study.unit, {})
        for key in VARIANTS
    }
    for tr, held in folds.split(study.x, study.a):
        weight = len(held) / study.n
        for name, fold in compare(study, tr, held, device=device).items():
            means, summary, influence = balancing._fold(
                study.a[held], signal[held], fold
            )
            result = fits[name]
            result.predictions[held] = fold.mu * study.unit
            for k, v in influence.items():
                result.weights.setdefault(k, np.zeros((study.n, 2)))[held] = v * weight
            for k, v in means.items():
                result.levels.setdefault(k, np.zeros(2))[:] += v * (weight * study.unit)
            for k, v in summary.items():
                result.diagnostics[k] = result.diagnostics.get(k, 0.0) + v * weight
    return fits
