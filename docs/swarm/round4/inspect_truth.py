"""Independent forward calculations for observed censor pathways, no model fitting."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r6_dgps as r6
from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH

tokenizer = Tokenizer.from_file(
    str(Path(DEFAULT_CLINICAL_ENCODER_PATH) / "tokenizer.json")
)
for site in [r6.R6_SEALED_CTX_LEXICON, r6.R6_SEALED_Q_LEXICON]:
    for pair in site["sleep"]:
        lengths = {len(s) for s in pair.values()}
        tokens = [tokenizer.encode(s).ids for s in pair.values()]
        assert len(lengths) == 1 and len(tokens[0]) == len(tokens[1])
        assert sum(x != y for x, y in zip(*tokens, strict=True)) == 1
print("whole-note character and subtoken counts matched")
for spec, law in zip(
    r6._SPECS, r6.get_adversarial_healthcare_r6_sealed_eval_laws(), strict=True
):
    p = law.sampler.keywords["p"]
    assert abs(np.sum(p.mass) - 1) < 2e-15 and np.min(p.mass) > 0
    assert np.isfinite(p.mu).all() and np.isfinite(p.var).all() and (p.var >= 0).all()
    assert np.all(p.lower <= p.mu) and np.all(p.mu <= p.upper)
    s, t = law.sample_draw(0)
    mu, var = p.mu, p.var
    if spec.kind == "rmst":
        # Enumerate observed events, observed censoring and post-H survivors.
        cuts = np.arange(15.0, 180.0, 30.0)
        mid = cuts + 7.5
        unc = 15**2 / 12
        eprob = 1 - p.hazard
        survive = np.cumprod(eprob, axis=2)
        enter = np.concatenate(
            [np.ones_like(survive[:, :, :1]), survive[:, :, :-1]], axis=2
        )
        eventmass = p.hazard * enter
        mu = eventmass @ mid + 180 * survive[:, :, -1]
        var = eventmass @ (mid**2 + unc) + 180**2 * survive[:, :, -1] - mu**2
        np.testing.assert_allclose(p.mu, mu)
        np.testing.assert_allclose(p.var, var)
        for arm in [0, 1]:
            supported_cut = np.where(p.dropout[:, arm, :] == 1, cuts, 180).min(axis=1)
            before = cuts < supported_cut[:, None]
            observed = eventmass[:, arm, :] * before
            m = observed @ mid
            lo = m + (1 - observed.sum(axis=-1)) * supported_cut
            hi = m + (1 - observed.sum(axis=-1)) * 180
            np.testing.assert_allclose(p.lower[:, arm], lo)
            np.testing.assert_allclose(p.upper[:, arm], hi)
        if spec.partial:
            continue
        # Conditional mean times just before and after each event window.
        before = np.cumsum((eventmass * mid)[:, :, ::-1], axis=2)[:, :, ::-1]
        before = (before + 180 * survive[:, :, -1:]) / enter
        after = np.concatenate(
            [before[:, :, 1:], 180 * np.ones_like(before[:, :, :1])], 2
        )
        g = np.cumprod(1 - p.dropout, 2)
        prevg = np.concatenate([np.ones_like(g[:, :, :1]), g[:, :, :-1]], 2)
        to_here = np.cumsum((after - before) / g, axis=2)
        prev = np.concatenate(
            [np.zeros_like(to_here[:, :, :1]), to_here[:, :, :-1]], axis=2
        )
        omass = eventmass * g
        cmass = enter * prevg * p.dropout
        end = survive[:, :, -1] * g[:, :, -1]
        np.testing.assert_allclose(omass.sum(2) + cmass.sum(2) + end, 1)
        obs = prev + (mid - before) / g
        np.testing.assert_allclose(
            (omass * obs + cmass * prev).sum(2) + end * to_here[:, :, -1], 0, atol=1e-11
        )
        var = (omass * (obs**2 + unc / g**2) + cmass * prev**2).sum(2) + end * to_here[
            :, :, -1
        ] ** 2
        np.testing.assert_allclose(p.eif_var, var)
    if spec.kind == "binary":
        assert np.min(mu) >= 0 and np.max(mu) <= 1
        np.testing.assert_allclose(p.var, mu * (1 - mu))
    tau = mu[:, 1] - mu[:, 0]
    np.testing.assert_allclose(t.ate_pop, np.sum(p.mass * tau))
    if spec.partial:
        continue
    var_pop = np.sum(
        p.mass * (var[:, 0] / (1 - p.e) + var[:, 1] / p.e + (tau - t.ate_pop) ** 2)
    )
    np.testing.assert_allclose(t.eif_var_pop, var_pop)
    np.testing.assert_allclose(t.eif_se_n**2 * s.n_ctx, var_pop)
print("finite-grid bounds, moments and observed-path EIF variance checked")
