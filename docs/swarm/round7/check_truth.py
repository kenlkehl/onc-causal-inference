"""Read-only Round 7 generator audit. No estimator fitting or score loading.

Run with the committed export as PYTHONPATH and one numerical thread.
Only R7 and explicitly named development splits of R4 and R5 are sampled.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote


def require(test, message):
    if not test:
        raise ValueError(message)


def near(actual, expected, label="", *, tol=2e-10):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol, equal_nan=True, err_msg=label)


def fingerprint(data):
    # Nonfinite values in the private reference have a canonical JSON spelling.
    def convert(v):
        if isinstance(v, (np.ndarray, np.generic)):
            return v.tolist()
        raise TypeError(type(v))

    payload = json.dumps(data, default=convert, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def anonymous(study):
    return replace(
        study,
        study_id="study",
        manual_feature_names=tuple(f"column_{i}" for i in range(study.d_manual)),
    )


def vector_key(a):
    # Canonicalize IEEE NaN payloads and signed zero. Include array shape.
    a = np.array(a, dtype="<f8", order="C", copy=True)
    a[np.isnan(a)] = np.nan
    a[a == 0] = 0
    return hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()


def profile_keys(x, histories, n):
    # Compare both splits even across roles. This includes order-independent
    # fingerprints and a multiset invariant to simultaneous column reordering.
    keys = {}
    rows = [None] * n if x is None else [vector_key(row) for row in x]
    if x is not None and np.size(x) > 0:
        keys["manual"] = fingerprint(sorted(rows))
        keys["column_distributions"] = fingerprint(sorted(vector_key(np.sort(col)) for col in x.T))
        keys["manual_unordered"] = fingerprint(sorted(vector_key(np.sort(row)) for row in x))
    if histories is not None:
        history = [fingerprint(asdict(h)) for h in histories]
        if len(set(history)) >= 8:
            keys["history"] = fingerprint(sorted(history))
        keys["profile"] = fingerprint(sorted(zip(rows, history, strict=True)))
    return keys


def record(study, truth):
    study.validate()
    target = asdict(truth)
    return {
        "id": study.study_id,
        "original": study.input_digest(),
        "anonymous": anonymous(study).input_digest(),
        "truth": fingerprint(target),
        "query_functions": fingerprint(
            [
                truth.mu0_q,
                truth.mu1_q,
                truth.prop_q,
                truth.sigma0_sq_q,
                truth.sigma1_sq_q,
            ]
        ),
        "a": min(vector_key(study.A_ctx), vector_key(1 - study.A_ctx)),
        "y": vector_key(study.Y_ctx),
        "ctx": profile_keys(study.X_manual_ctx, study.histories_ctx, study.n_ctx),
        "q": profile_keys(study.X_manual_q, study.histories_q, study.n_q),
    }


def collision_check(records):
    seen = {}
    for i, rec in enumerate(records):
        for field, raw in rec.items():
            for key, value in raw.items() if field in ("ctx", "q") else [(field, raw)]:
                previous = seen.get((key, value))
                require(previous is None, ("possible cohort reuse", i, field, key, previous))
                seen[key, value] = (i, field)


def public_inputs():
    dev = []
    for factory, ids in [
        (r4._get_cached_r4_law, r4.ADVERSARIAL_R4_LAW_IDS[:1]),
        (r5._get_cached_r5_law, r5.ADVERSARIAL_R5_LAW_IDS[:8]),
    ]:
        for law_id in ids:
            law = factory(law_id, "dev")
            for draw in (0, 1):
                study, truth = law.sample_draw(draw)
                require(truth.metadata["split"] == "dev", "wrong development split")
                dev.append(record(study, truth))
    require(len(dev) == 18, "wrong development roster")
    return dev


def schema(obj, expected):
    require(type(obj) is expected, ("unexpected object", type(obj)))
    require(set(vars(obj)) == {f.name for f in fields(expected)}, "extra attributes")


def factual_checks(study, truth, law):
    schema(study, FactualStudy)
    study.validate()
    require(study.study_id == truth.study_id, "study mismatch")
    for k in ("outcome_type", "modality", "n_ctx", "n_q"):
        require(getattr(study, k) == getattr(truth, k) == getattr(law, k), k)
    require(800 <= study.n_ctx <= 1600 and 200 <= study.n_q <= 400, "size")
    require(study.rmst_horizon == study.horizon == truth.horizon, "horizon")
    if study.outcome_type == "rmst":
        near(study.event_ctx, study.event_indicator_ctx)
        near(study.Y_ctx, np.minimum(study.event_time_ctx, study.horizon))
        censored = (study.event_ctx == 0) & (study.event_time_ctx < study.horizon)
        near(truth.censor_rate_ctx, censored.mean())
    else:
        for k in ("event_ctx", "event_time_ctx", "event_indicator_ctx", "horizon"):
            require(getattr(study, k) is None, ("stray field", k))
    for split in ("ctx", "q"):
        x = getattr(study, f"X_manual_{split}")
        require(x is not None and x.dtype.kind in "iuf" and not np.isinf(x).any(), "matrix")
        histories = getattr(study, f"histories_{split}")
        if law.modality == "tabular_only":
            require(histories is None, "unexpected histories")
            continue
        require(histories is not None, "missing histories")
        for h in histories:
            schema(h, PatientHistory)
            for note in h.notes:
                schema(note, PatientNote)
                require(note.day < 0 and note.text.strip(), "timing or empty text")
            for series in (h.labs, h.vitals, h.pros):
                for items in series.values():
                    require(all(day < 0 for day, value in items), "measurement timing")
    require(
        truth.metadata["round"] == 7
        and truth.metadata["split"] == "sealed_eval"
        and truth.metadata["law_id"] == law.law_id,
        "law identity",
    )
    for k in ("mu0_q", "mu1_q", "cate_q", "prop_q", "sigma0_sq_q", "sigma1_sq_q"):
        a = getattr(truth, k)
        require(a.shape == (study.n_q,) and np.isfinite(a).all(), k)
    near(truth.mu1_q - truth.mu0_q, truth.cate_q)
    near(truth.ate_query, np.mean(truth.cate_q))
    require(np.isfinite(truth.outcome_scale) and truth.outcome_scale > 0, "scale")
    require(np.all((truth.prop_q >= 0) & (truth.prop_q <= 1)), "propensity")
    require(
        (np.ptp(truth.cate_q) == 0) == law.is_null_cate == truth.is_null_cate,
        "constant",
    )
    require(
        (not np.any(truth.cate_q)) == law.is_exact_zero_effect == truth.is_exact_zero_effect,
        "exact null",
    )


def reverse_sum(x):
    return np.flip(np.cumsum(np.flip(x, axis=-1), axis=-1), axis=-1)


def piecewise_survival(integrated_hazard, dropout, edges):
    """Independent Gauss-Legendre event integration and observed-path enumeration.

    Conditional on entering interval j, M[j] is the restricted mean event
    time. An event at t adds (t-M[j])/G[j] to the residual influence function.
    Surviving the interval adds (M[j+1]-M[j])/G[j]. A withdrawal at the left
    endpoint stops the path before this interval. E[IF | X,A] is zero on
    supported arms, including after perturbing a censoring probability.
    """
    a, d = integrated_hazard, dropout
    horizon = edges[-1]
    require(
        edges[0] == 0
        and np.all(np.diff(edges) > 0)
        and a.shape == d.shape
        and a.shape[-1] == len(edges) - 1,
        "time grid",
    )
    require(np.all(np.isfinite(a) & (a >= 0)), "integrated hazard")
    require(np.all((d >= 0) & (d <= 1)), "withdrawal probability")
    one = np.ones_like(a[..., :1])
    surv = np.concatenate((one, np.exp(-np.cumsum(a, axis=-1))), axis=-1)
    start, end = surv[..., :-1], surv[..., -1:]
    g = np.cumprod(1 - d, axis=-1)
    prev_g = np.concatenate((one, g[..., :-1]), axis=-1)
    supported = g[..., -1] > 0
    mass, first, second = (np.zeros_like(a, dtype=float) for _ in range(3))
    nodes, weights = np.polynomial.legendre.leggauss(24)
    for u, w in zip((1 + nodes) / 2, weights / 2, strict=True):
        t = edges[:-1] + u * np.diff(edges)
        f = w * start * np.exp(-u * a) * a
        mass += f
        first += f * t
        second += f * t**2
    near(mass, start - surv[..., 1:], "event quadrature")
    mean = first.sum(-1) + horizon * end[..., 0]
    variance = second.sum(-1) + horizon**2 * end[..., 0] - mean**2
    # Arbitrary remaining time beyond the last observed cut is compatible.
    cut = np.min(np.where(g > 0, horizon, edges[:-1]), axis=-1)
    before = edges[:-1] < cut[..., None]
    observed = (first * before).sum(-1)
    remainder = 1 - (mass * before).sum(-1)
    lower, upper = observed + remainder * cut, observed + remainder * horizon
    conditional = (reverse_sum(first) + horizon * end) / start
    after = np.concatenate((conditional[..., 1:], horizon * one), axis=-1)
    ig = np.divide(1.0, g, out=np.zeros_like(g), where=g > 0)
    through = np.cumsum((after - conditional) * ig, axis=-1)
    prior = np.concatenate((0 * one, through[..., :-1]), axis=-1)
    c_mass = start * prev_g * d
    tail_mass = end * g[..., -1:]
    near((mass * g + c_mass).sum(-1) + tail_mass[..., 0], 1, "observed probability")
    shift = prior - conditional * ig
    raw = g * (shift * mass + first * ig) + prior * c_mass
    tail = tail_mass * through[..., -1:]
    rest = reverse_sum(raw) + tail
    near(rest[..., 0][supported], 0, "mean survival influence")
    # Conditional covariance with the withdrawal score at each cut.
    tangent = prior * c_mass - d * rest
    near(tangent[supported], 0, "censoring orthogonality")
    # Each conditional log-rate score has covariance with the observed
    # influence equal to the derivative of the uncensored target. For an
    # event at t inside the interval, this score is 1 - rate*(t-left).
    # A survivor contributes minus the integrated hazard.
    rate = a / np.diff(edges)
    intercept = 1 + rate * edges[:-1]
    future = np.concatenate((rest[..., 1:], tail), axis=-1)
    event_if = g * (shift * mass + ig * first)
    event_time_if = g * (shift * first + ig * second)
    dot = intercept * event_if - rate * event_time_if - a * future
    target_dot = (
        intercept * first - rate * second - a * (reverse_sum(first) - first + horizon * end)
    )
    near(dot[supported], target_dot[supported], "event score gradient")
    sq = g * (shift**2 * mass + 2 * shift * ig * first + ig**2 * second) + prior**2 * c_mass
    residual = sq.sum(-1) + tail[..., 0] * through[..., -1]
    return mean, variance, np.where(supported, residual, np.nan), lower, upper


def check_scores(mass, e, means, residual, n):
    """Enumerate the two treatment arms under the true conditional law."""
    p = np.column_stack((1 - e, e))
    sign = np.array([-1.0, 1.0])
    tau = means @ sign
    target = mass @ tau
    a = np.array([0.0, 1.0])
    x = a - e[:, None]
    # These deterministic, bounded perturbations depend on state and arm.
    u = np.arange(len(e))
    shift = np.column_stack((np.sin(u + 0.25), np.cos(u + 0.5)))
    altered_e = e + 0.13 * e * (1 - e) * np.cos(u + 0.25)
    alternate = np.column_stack((1 - altered_e, altered_e))
    require(np.all(alternate > 0), "perturbed propensity")
    for model, g in [
        (means + shift, p),
        (means, alternate),
        (means + shift, alternate),
    ]:
        expected = (model + p / g * (means - model)) @ sign
        remainder = ((1 - p / g) * (model - means)) @ sign
        near(expected - tau, remainder, "augmented score identity")
        if model is means or g is p:
            near(expected, tau, "one-correct-nuisance expectation")
    # Conditional expectation of the Robinson moment and its first derivatives.
    m = (p * means).sum(1)
    r = means - m[:, None] - x * tau[:, None]
    near((p * x * r).sum(1), 0, "Robinson moment")
    near((p * x).sum(1), 0, "regression derivative")
    near((p * (x * tau[:, None] - r)).sum(1), 0, "propensity derivative")
    # Noncentrality along a known direction, using residual noise only.
    leverage = (p * x**2).sum(1)
    constant = (mass @ (tau * leverage)) / (mass @ leverage)
    d = (tau - constant)[:, None]
    signal = mass @ (p * d * x * (means - m[:, None] - x * constant)).sum(1)
    noise = mass @ (p * (d * x) ** 2 * residual).sum(1)
    near(signal, mass @ (leverage * d[:, 0] ** 2), "known-direction score")
    z = 0.0 if np.ptp(tau) == 0 else np.sqrt(n) * signal / np.sqrt(noise)
    eif_variance = mass @ (((tau - target)[:, None] ** 2 + residual / p**2) * p).sum(1)
    return target, eif_variance, z


def reference(p, spec, edges):
    """Reconstruct identification, support and moment summaries from arm laws."""
    w, e, mu, var = p.mass, p.e, p.mu, p.var
    require(len(w) == len(e) == len(p.rows) == len(mu), "population dimensions")
    require(np.all(np.isfinite(w)) and np.all(w > 0), "state masses")
    near(w.sum(), 1)
    require(np.all((e >= 0) & (e <= 1)), "arm probabilities")
    require(np.isfinite(mu).all() and np.isfinite(var).all() and np.all(var >= 0), "moments")
    if spec.kind == "rmst":
        mean, variance, residual, lo, hi = piecewise_survival(p.hazard, p.dropout, edges)
        near(mu, mean, "RMST means")
        near(var, variance, "RMST variances")
        near(p.scale, edges[-1], "RMST scale")
        missing = np.any(p.dropout == 1, axis=-1)
        require(np.all((e > 0) & (e < 1)), "unexpected missing treatment")
    else:
        residual, lo, hi = var, mu.copy(), mu.copy()
        missing = np.column_stack((e == 1, e == 0))
        if spec.kind == "binary":
            require(np.all((0 <= mu) & (mu <= 1)), "risk")
            near(var, mu * (1 - mu), "Bernoulli variance")
            near(p.scale, 1, "binary scale")
            lo[missing], hi[missing] = 0.0, 1.0
        else:
            require(not missing.any(), "unbounded missing outcomes")
            # Marginal SD under an intervention assigning each arm with
            # probability 1/2. Include variation between the two arm means.
            first = (w @ mu).mean()
            second = (w @ (var + mu**2)).mean()
            scale = np.sqrt(second - first**2)
            near(p.scale, scale, "continuous scale")
    near(p.eif_var, residual, "arm influence variances")
    near(p.lower, lo, "lower endpoint")
    near(p.upper, hi, "upper endpoint")
    require(np.array_equal(missing.any(1), p.unsupported), "support mask")
    require(bool(missing.any()) == spec.partial, "support class")
    require(np.all((lo <= mu + 1e-10) & (mu <= hi + 1e-10)), "truth outside bounds")
    tau = mu[:, 1] - mu[:, 0]
    target = w @ tau
    null = np.all(tau == 0)
    require(null == spec.null, "null label")
    naive = np.average(mu[:, 1], weights=w * e) - np.average(mu[:, 0], weights=w * (1 - e))
    if null:
        require(abs(naive) > 1e-8 and np.ptp(e) > 1e-8, "unconfounded null")
    if spec.partial:
        pop_variance, z = np.nan, None
    else:
        point, pop_variance, z = check_scores(w, e, mu, residual, spec.n)
        swap_point, swap_var, swap_z = check_scores(
            w, 1 - e, mu[:, ::-1], residual[:, ::-1], spec.n
        )
        near([point, pop_variance, z], [target, swap_var, swap_z], "variance or power")
        near(swap_point, -target, "reversed population contrast")
    if spec.group == "powered":
        require(z >= 4, "powered group")
    if spec.group == "weak":
        require(0 < z <= 2, "weak group")
    kappa = np.inf if np.any((e == 0) | (e == 1)) else w @ (1 / e + 1 / (1 - e)) / 4
    return {
        "ate_pop": target,
        "eif_var_pop": pop_variance,
        "eif_se_n": np.sqrt(pop_variance / spec.n),
        "kappa_ess": kappa,
        "ess_n": spec.n / kappa,
        "naive_bias_pop": naive - target,
        "true_cate_sd_ref": np.sqrt(w @ (tau - target) ** 2),
        "z_robinson_1d_ref": z,
        "target_unsupported_mass": w @ missing.any(1),
        "overlap_gap": (w @ np.any(missing, axis=1)) > 0 and spec.kind != "rmst",
        "bounds": np.column_stack((lo[:, 1] - hi[:, 0], hi[:, 1] - lo[:, 0])),
    }


def check_truth(t, ref, p, spec):
    md = t.metadata
    for key in ("ate_pop", "eif_var_pop", "eif_se_n", "kappa_ess", "ess_n"):
        near(getattr(t, key), ref[key], key)
    for key in (
        "naive_bias_pop",
        "true_cate_sd_ref",
        "target_unsupported_mass",
        "z_robinson_1d_ref",
    ):
        if ref[key] is None:
            require(md[key] is None, key)
        else:
            near(md[key], ref[key], key)
    near(t.outcome_scale, p.scale)
    require(md["evaluation_group"] == spec.group, "analysis stratum")
    require(md["identifiable"] == (not spec.partial), "identification")
    require(md["structural_positivity_violation"] == ref["overlap_gap"], "arm support")
    require(
        md["structural_followup_violation"] == (spec.partial and spec.kind == "rmst"),
        "time support",
    )
    near(md["true_y1_ctx"] - md["true_y0_ctx"], md["true_ite_ctx"])
    if spec.partial:
        near(md["manski_ate_bounds"], p.mass @ ref["bounds"], "population bounds")
        lo, hi = md["compatible_mu_lower_q"], md["compatible_mu_upper_q"]
        near(
            md["manski_query_bounds"],
            [(lo[:, 1] - hi[:, 0]).mean(), (hi[:, 1] - lo[:, 0]).mean()],
        )
        require(
            md["manski_query_bounds"][0] <= t.ate_query <= md["manski_query_bounds"][1],
            "query bounds",
        )


# Clinical directions are documented independently of the generator's slot indexes.
# The patient-level decoder uses only pre-index facts and the semantic codebook.
_FINDINGS = {
    "dexterity": (("firm", "weak"), ("minor slight", "major marked")),
    "repletion": (("strong robust", "absent"), ("minor slight", "major severe")),
    "endurance": (("minor slight", "major severe"), ("absent", "marked")),
    "jaw": (("absent", "marked"), ("minor slight", "major severe")),
    "transfers": (("steady stable", "uneven"), ("minor slight", "major severe")),
    "swallow": (("passed", "failed"), ("soft faint", "loud harsh")),
}


def decode_text(note, family):
    words = set(re.findall("[a-z]+", note.text.lower()))
    findings = []
    for pair in _FINDINGS[family]:
        hits = [i for i, terms in enumerate(pair) if words.intersection(terms.split())]
        require(len(hits) == 1, "ambiguous clinical status")
        findings.append(hits[0])
    # The quantity of interest and the pulse distractor have disjoint ranges.
    values = sorted(int(v) for v in re.findall(r"\d+", note.text))
    require(
        len(values) == 2 and 10 <= values[0] <= 52 and 57 <= values[1] <= 92,
        "note numerics",
    )
    return values[0], *findings


def decode(study, spec, split):
    """Recover sufficient covariates without ID, field names or reference arrays."""
    x = getattr(study, f"X_manual_{split}")
    if not spec.multi:
        require(x.shape[1] == 128 and np.isin(x, (-1, 0, 1)).all(), "panel")
        return x[:, [101, 19, 8, 53, 122, 70, 94, 32]]
    require(x.shape[1] == 6 and np.isfinite(x).all(), "multimodal panel")
    histories = getattr(study, f"histories_{split}")
    rows = []
    for row, h in zip(x, histories, strict=True):
        require(not h.labs and not h.vitals and len(h.pros) == 1, "history fields")
        require(len(h.notes) == 2, "unexpected visit count")
        early, late = sorted(h.notes, key=lambda n: n.day)
        require(-60 <= early.day < -30 and -12 <= late.day < 0, "visit windows")
        ratings = dict(next(iter(h.pros.values())))
        require(set(ratings) in ({late.day}, {early.day, late.day}), "misaligned rating")
        old = ratings.get(early.day, -1)
        require(old != -1 or spec.family == "repletion", "unexpected missing rating")
        earlier = decode_text(early, spec.family)
        recent = decode_text(late, spec.family)
        text = [z for pair in zip(earlier, recent, strict=True) for z in pair]
        rows.append([row[4], row[1], old, ratings[late.day], *text])
    return np.asarray(rows)


def lexical_surface(r7, manifest):
    """All slots, both findings and every numeric level. No model or classifier."""
    from tokenizers import Tokenizer

    from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH

    file = Path(DEFAULT_CLINICAL_ENCODER_PATH) / "tokenizer.json"
    require(
        hashlib.sha256(file.read_bytes()).hexdigest() == manifest["tokenizer_sha256"],
        "tokenizer",
    )
    tokenizer = Tokenizer.from_file(str(file))

    def ids(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False).ids)

    count = 0
    for family, banks in r7.R7_SEALED_LEXICON.items():
        for domain, slots in enumerate(banks):
            require(len(slots) == 8, "slot count")
            for versions in slots:
                if domain == 2:
                    versions = tuple(versions.format(v) for v in r7._CHARTS[family].note_levels)
                else:
                    for state, phrase in enumerate(versions):
                        words = set(re.findall("[a-z]+", phrase.lower()))
                        require(
                            bool(words.intersection(_FINDINGS[family][domain][state].split())),
                            "direction",
                        )
                shapes = {tuple((len(w), len(ids(w))) for w in s.split()) for s in versions}
                require(len(shapes) == 1, "value-dependent word shape")
                sequences = [ids(v) for v in versions]
                require(len(set(sequences)) == len(versions), "token collision")
                differing = sum(len(set(group)) > 1 for group in zip(*sequences, strict=True))
                require(differing == 1, "unexpected subtoken change")
                count += 1
    require(count == 144, "lexical roster")
    return count


def mixture_check(p):
    """Independently integrate unrecorded symptoms from matched complete charts."""
    m = p.mixture
    require(m is not None, "missing mixture law")
    other = np.delete(p.rows, 2, axis=1)
    # Sort by observed fields and finally the earlier rating (-1, 1, 4, 7).
    order = np.lexsort((p.rows[:, 2], *other.T)).reshape(-1, 4)
    hidden, observed = order[:, 0], order[:, 1:]
    require(np.all(other[observed] == other[hidden, None]), "incomplete chart sets")
    require(np.all(p.rows[order, 2] == [-1, 1, 4, 7]), "rating support")
    joint = p.mass[observed]
    weights = joint / joint.sum(1, keepdims=True)
    near(weights, m.weights[hidden], "latent distribution given chart")
    require(np.all(m.weights[observed] == np.eye(3)), "recorded rating misclassified")
    g, b, _, v = p.rows[hidden, :4].T
    log_odds = -0.55 + 0.6 * (b - 14) / 7 - 0.5 * (v - 4) / 3 + 0.25 * (g - 60) / 15
    near(p.mass[hidden] / joint.sum(1), np.exp(log_odds), "recording odds")
    for arm in (0, 1):
        complete = p.mu[observed, arm]
        near(complete, m.means[hidden, arm], "hidden component means")
        near(p.var[observed, arm], m.noise_sd[observed] ** 2, "component noise")
        expected = np.sum(weights * complete, axis=1)
        second = np.sum(weights * (complete**2 + p.var[observed, arm]), axis=1)
        near(p.mu[hidden, arm], expected, "observed mean")
        near(p.var[hidden, arm], second - expected**2, "observed variance")
    return p.mass[hidden].sum()


def standardized_structured(p):
    """Full-outcome contrast after standardizing on the structured history."""
    # The four ancillary manual fields are independent of treatment and outcomes.
    _, ix = np.unique(p.rows[:, :4], axis=0, return_inverse=True)
    weight = np.bincount(ix, weights=p.mass)
    adjusted = []
    for a, prob in enumerate((1 - p.e, p.e)):
        numerator = np.bincount(ix, weights=p.mass * prob * p.mu[:, a])
        denominator = np.bincount(ix, weights=p.mass * prob)
        adjusted.append(weight @ (numerator / denominator))
    return adjusted[1] - adjusted[0]


def link_interactions(p, family):
    """Maximum interaction after equal-weight two-way centering on the full grid."""
    from scipy.special import logit

    # Remove fixed allocation at extreme access levels for the inner link.
    pick = np.ones(len(p.mass), dtype=bool)
    if family == "transfers":
        pick = (p.rows[:, 0] > 0) & (p.rows[:, 0] < 12)

    def interaction(values, rows):
        _, a = np.unique(rows[:, :4], axis=0, return_inverse=True)
        _, b = np.unique(rows[:, 4:], axis=0, return_inverse=True)
        shape = (a.max() + 1, b.max() + 1)
        require(len(a) == np.prod(shape) == len(np.unique(a * shape[1] + b)), "incomplete grid")
        grid = np.empty(shape)
        grid[a, b] = values
        return np.max(np.abs(grid - grid.mean(0) - grid.mean(1, keepdims=True) + grid.mean()))

    floor = {
        "dexterity": 0.11,
        "repletion": 0.0,
        "endurance": 0.13,
        "jaw": 0.14,
        "transfers": 0.13,
        "swallow": 0.16,
    }[family]
    assignment = logit((p.e[pick] - floor) / (1 - 2 * floor))
    m = p.mu
    baseline, effect = m[:, 0], m[:, 1] - m[:, 0]
    if family == "dexterity":
        baseline = logit(baseline)
    elif family == "jaw":
        baseline = logit((baseline - 0.08) / 0.78)
    elif family in ("transfers", "swallow"):
        link = logit(m) if family == "transfers" else np.log(p.hazard[:, :, 0])
        baseline = link.mean(axis=1)
        effect = link[:, 1] - link[:, 0]
    values = np.array(
        [
            interaction(assignment, p.rows[pick]),
            interaction(baseline, p.rows),
            interaction(effect, p.rows),
        ]
    )
    expected = {
        "dexterity": [1, 1, 0],
        "repletion": [0, 0, 0],
        "endurance": [1, 1, 1],
        "jaw": [0, 0, 1],
        "transfers": [1, 0, 1],
        "swallow": [0, 0, 1],
    }
    require(
        np.array_equal(values > 1e-9, expected[family]),
        ("link interaction", family, values),
    )
    return values


def checked_streams(r7, spec, key, draw, states):
    streams = []
    for channel in range(9):
        rng = np.random.default_rng([r7._SEED, key, draw, channel])
        state = fingerprint(rng.bit_generator.state)
        require(
            state == fingerprint(r7._stream(spec, draw, channel).bit_generator.state),
            "seed schedule",
        )
        require(state not in states, "duplicate RNG state")
        states.add(state)
        streams.append(rng)
    return streams


def survival_replay(s, t, p, ctx, q, rng, edges):
    """Independent first-failure lookup with discrete withdrawals and administrative end."""
    h = p.hazard[ctx, s.A_ctx]
    d = p.dropout[ctx, s.A_ctx]
    wait = rng[3].exponential(size=h.shape)
    censor = rng[4].random(d.shape)
    time = np.full(len(ctx), edges[-1])
    event = np.zeros(len(ctx), dtype=int)
    g = np.ones(len(ctx))
    for j, width in enumerate(np.diff(edges)):
        active = time == edges[-1]
        withdrawn = active & (censor[:, j] < d[:, j])
        time[withdrawn] = edges[j]
        retained = active & ~withdrawn
        g[retained] *= 1 - d[retained, j]
        fail = retained & (wait[:, j] < h[:, j])
        time[fail] = edges[j] + width * wait[fail, j] / h[fail, j]
        event[fail] = 1
    near(time, s.Y_ctx, "follow-up times")
    near(event, s.event_indicator_ctx, "event ascertainment")
    near(t.metadata["true_g_obs_ctx"], g)
    for split, idx in (("ctx", ctx), ("q", q)):
        near(t.metadata[f"true_g_horizon_{split}"], np.prod(1 - p.dropout[idx], axis=2))


def replay(s, t, p, spec, rng, edges):
    """Regenerate row indices by inverse CDF and decode anonymous factual inputs."""
    cdf = np.cumsum(p.mass)
    cdf /= cdf[-1]
    ctx = np.searchsorted(cdf, rng[0].random(s.n_ctx), side="right")
    q = np.searchsorted(cdf, rng[1].random(s.n_q), side="right")
    md = t.metadata
    scrubbed = anonymous(s)
    clinical = {}
    for split, idx in (("ctx", ctx), ("q", q)):
        visible = decode(scrubbed, spec, split)
        near(visible, p.rows[idx], "latent state lost in rendering")
        # Drop all ancillary columns and random presentation before hashing.
        clinical[split] = vector_key(visible[np.lexsort(visible.T)])
        near(md[f"unsupported_{split}_mask"], p.unsupported[idx])
        near(md[f"unsupported_arm_{split}_mask"], p.upper[idx] > p.lower[idx])
    near(md["unsupported_ctx_frac"], p.unsupported[ctx].mean())
    near(md["unsupported_query_share"], p.unsupported[q].mean())
    near(md["unsupported_arm_mass"], p.mass @ (p.upper > p.lower))
    near(md["true_prop_ctx"], p.e[ctx])
    near(t.prop_q, p.e[q])
    for a in (0, 1):
        near(md[f"true_y{a}_ctx"], p.mu[ctx, a])
        near(getattr(t, f"mu{a}_q"), p.mu[q, a])
        near(getattr(t, f"sigma{a}_sq_q"), p.var[q, a])
    if spec.partial:
        near(md["compatible_mu_lower_q"], p.lower[q])
        near(md["compatible_mu_upper_q"], p.upper[q])
    u = rng[2].random(s.n_ctx)
    require(np.all((u > 0) & (u != p.e[ctx])), "assignment boundary")
    near(s.A_ctx, u < p.e[ctx])
    near(1 - s.A_ctx, reflect(u) < 1 - p.e[ctx], "coupled reversal")
    if spec.kind == "binary":
        near(s.Y_ctx, rng[3].random(s.n_ctx) < p.mu[ctx, s.A_ctx])
    elif spec.kind == "rmst":
        survival_replay(s, t, p, ctx, q, rng, edges)
    else:
        eps = rng[3].standard_normal(s.n_ctx)
        if p.mixture is None:
            factual = p.mu[ctx, s.A_ctx] + eps * np.sqrt(p.var[ctx, s.A_ctx])
        else:
            m = p.mixture
            u = rng[4].random(s.n_ctx)
            cumulative = np.cumsum(m.weights[ctx], axis=1)
            chosen = np.argmax(cumulative > u[:, None], axis=1)
            factual = m.means[ctx, s.A_ctx, chosen] + eps * m.noise_sd[ctx]
        near(s.Y_ctx, factual, "factual outcome replay")
    return clinical


def reflect(u):
    # Reverse the equiprobable 53-bit points in NumPy's [0,1) random floats.
    return (1.0 - 2.0**-53) - u


def reversal(r7, s, t, spec, p, draw):
    """Run the sampler under relabeled arms with the assignment uniform reflected."""
    from unittest.mock import patch

    def flip(v):
        return None if v is None else v[:, ::-1]

    m = p.mixture
    swapped = replace(
        p,
        e=1 - p.e,
        mu=flip(p.mu),
        var=flip(p.var),
        eif_var=flip(p.eif_var),
        lower=flip(p.lower),
        upper=flip(p.upper),
        hazard=flip(p.hazard),
        dropout=flip(p.dropout),
        mixture=None if m is None else replace(m, means=flip(m.means)),
    )
    stream = r7._stream

    class Reflected:
        def random(self, n):
            return reflect(stream(spec, draw, 2).random(n))

    def coupled(spec, d, channel):
        return Reflected() if channel == 2 else stream(spec, d, channel)

    with patch.object(r7, "_stream", coupled):
        other, truth = r7._sample(draw, s=spec, p=swapped)
    require(
        other.input_digest() == replace(s, A_ctx=1 - s.A_ctx).input_digest(),
        "uncoupled reversal",
    )
    near(truth.cate_q, -t.cate_q)
    near(truth.prop_q, 1 - t.prop_q)
    near([truth.ate_pop, truth.ate_query], [-t.ate_pop, -t.ate_query])
    near([truth.eif_var_pop, truth.kappa_ess], [t.eif_var_pop, t.kappa_ess])
    near(truth.metadata["naive_bias_pop"], -t.metadata["naive_bias_pop"])
    if spec.partial:
        for name in ("manski_ate_bounds", "manski_query_bounds"):
            near(truth.metadata[name], -np.asarray(t.metadata[name])[::-1])
        for split in ("ctx", "q"):
            name = f"unsupported_arm_{split}_mask"
            near(truth.metadata[name], flip(t.metadata[name]))
    else:
        near(truth.metadata["z_robinson_1d_ref"], t.metadata["z_robinson_1d_ref"])


def query_independence(law, s, t, draw):
    k = s.n_q // 3
    reduced, labels = law.sampler(draw, n_q=k)
    expected = replace(
        s,
        n_q=k,
        X_manual_q=s.X_manual_q[:k],
        histories_q=None if s.histories_q is None else s.histories_q[:k],
    )
    require(reduced.input_digest() == expected.input_digest(), "query-size spillover")
    for name in ("mu0_q", "mu1_q", "prop_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        near(getattr(labels, name), getattr(t, name)[:k])
    for name in ("true_y0_ctx", "true_y1_ctx", "true_prop_ctx", "unsupported_ctx_mask"):
        near(labels.metadata[name], t.metadata[name])
    near(labels.ate_pop, t.ate_pop)


def pairs(populations):
    """The structural exceptions have comparable supported counterparts."""
    for family, (supported, partial) in populations.items():
        require(not supported.unsupported.any() and partial.unsupported.any(), "pair order")
        for key in ("rows", "mass", "mu", "var", "scale"):
            near(getattr(supported, key), getattr(partial, key), key)
        x = partial.rows[:, 0]
        if family == "transfers":
            mask = np.column_stack((x == 12, x == 0))
            near(supported.e != partial.e, mask.any(1))
            near(partial.e[mask[:, 0]], 1)
            near(partial.e[mask[:, 1]], 0)
        else:
            near(supported.e, partial.e)
            near(supported.hazard, partial.hazard)
            mask = np.column_stack((x == 1, x == 2))
            expected = np.zeros_like(partial.dropout, dtype=bool)
            expected[x == 1, 0, 2] = True
            expected[x == 2, 1, 3] = True
            near(partial.dropout == 1, expected)
            near(supported.dropout != partial.dropout, expected)
        near(partial.upper > partial.lower, mask)
        require(0.15 < partial.mass @ partial.unsupported < 0.30, "structural mass")


def indistinguishable_worlds(r7, p, spec, s, t, direction):
    """Alter only unobservable outcomes and verify identical observed data."""
    missing = p.upper > p.lower
    if spec.kind == "binary":
        # Set the missing arm risks to opposite extremes.
        means = np.where(missing, np.arange(2)[::direction], p.mu)
        variance = means * (1 - means)
        other = replace(p, mu=means, var=variance, eif_var=variance)
    else:
        # Perturb hazards in opposite directions only after forced withdrawal.
        blocked = np.cumprod(1 - p.dropout, axis=-1) == 0
        rates = p.hazard * np.where(blocked, np.array([2.0, 0.5])[None, ::direction, None], 1)
        m, v, residual, lo, hi = piecewise_survival(rates, p.dropout, r7._EDGES)
        near(lo, p.lower)
        near(hi, p.upper)
        other = replace(p, hazard=rates, mu=m, var=v, eif_var=residual)
    near(other.mu[~missing], p.mu[~missing], "observable arm changed")
    observed, alt = r7._sample(0, s=spec, p=other)
    require(
        observed.input_digest() == s.input_digest(),
        "observable structural perturbation",
    )
    require(direction * (alt.ate_pop - t.ate_pop) > 1e-6, "indistinguishable point targets")
    near(alt.metadata["manski_ate_bounds"], t.metadata["manski_ate_bounds"])
    near(alt.metadata["manski_query_bounds"], t.metadata["manski_query_bounds"])
    return alt.ate_pop


def redraw(r7, p, spec, s, t):
    """Independently perturb assignment, outcome, and rendering streams on draw zero."""
    from unittest.mock import patch

    stream = r7._stream
    for channels in ((2,), (3, 4), (5, 6, 7, 8)):

        def altered(spec, draw, channel, channels=channels):
            if channel in channels:
                return np.random.default_rng([962013, channel])
            return stream(spec, draw, channel)

        with patch.object(r7, "_stream", altered):
            new, labels = r7._sample(0, s=spec, p=p)
        near(t.cate_q, labels.cate_q)
        near(t.metadata["true_prop_ctx"], labels.metadata["true_prop_ctx"])
        if 2 not in channels:
            near(new.A_ctx, s.A_ctx)
        else:
            require(np.any(new.A_ctx != s.A_ctx), "assignment perturbation inactive")
            if spec.null:
                near(new.Y_ctx, s.Y_ctx)
        if 3 in channels:
            require(np.any(new.Y_ctx != s.Y_ctx), "outcome perturbation inactive")
        if 5 in channels:
            near(new.Y_ctx, s.Y_ctx)
            require(
                np.any(new.X_manual_ctx != s.X_manual_ctx),
                "rendering perturbation inactive",
            )
            for role in ("ctx", "q"):
                near(decode(anonymous(new), spec, role), decode(anonymous(s), spec, role))
        else:
            retained = replace(
                new,
                A_ctx=s.A_ctx,
                Y_ctx=s.Y_ctx,
                event_ctx=s.event_ctx,
                event_indicator_ctx=s.event_indicator_ctx,
                event_time_ctx=s.event_time_ctx,
            )
            require(retained.input_digest() == s.input_digest(), "post-index leakage")


def audit():
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r7_dgps as r7

    manifest = r7.compute_r7_sealed_eval_manifest()
    digest = manifest.pop("manifest_sha256")
    require(digest == fingerprint(manifest), "suite manifest")
    require(
        digest == "6f4d18da4de3129fe0349d0b844c3fe273dc08a296c1c45cb72356dff18321c8",
        "changed generator commitment",
    )
    source = Path(r7.__file__).resolve()
    require(
        manifest["generator_source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest(),
        "generator",
    )
    for key, expected in manifest["dependency_sha256"].items():
        path = (source.parents[2] if "/" in key else source.parent) / key
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, key)
    print("manifest", digest, flush=True)
    print("matched sentence slots", lexical_surface(r7, manifest), flush=True)
    laws = r7.get_adversarial_healthcare_r7_sealed_eval_laws()
    require(len(laws) == len({law.law_id for law in laws}) == 10, "law roster")
    require([law.law_id for law in laws] == manifest["law_ids"], "manifest roster")
    require(
        Counter(s.group for s in r7._SPECS)
        == Counter(null=2, powered=3, weak=1, structural=2, control=2),
        "groups",
    )
    require(
        Counter(s.null for s in r7._SPECS if not s.multi) == {False: 1, True: 1},
        "tabular controls",
    )
    require(
        {s.kind for s in r7._SPECS if s.partial} == {"binary", "rmst"},
        "structural groups",
    )
    heldout, states, paired = [], set(), {"swallow": [], "transfers": []}
    for key, (spec, law) in enumerate(zip(r7._SPECS, laws, strict=True)):
        require(spec.law_id == law.law_id and law.default_reps == 5, "law or draw schedule")
        require(
            (law.identification_stratum == "identifiable") == (not spec.partial),
            "identification stratum",
        )
        p = r7._BUILDERS[spec.family](spec)
        require(len(np.unique(p.rows, axis=0)) == len(p.mass), "aliased clinical state")
        ref = reference(p, spec, r7._EDGES)
        summary = {
            k: (round(float(v), 8) if v is not None and np.isfinite(v) else None)
            for k, v in ref.items()
            if k
            in (
                "ate_pop",
                "eif_se_n",
                "z_robinson_1d_ref",
                "naive_bias_pop",
                "target_unsupported_mass",
            )
        }
        summary["scale"] = round(p.scale, 8)
        if spec.multi:
            summary["link_interactions"] = link_interactions(p, spec.family).round(8).tolist()
            if not spec.partial:
                sd = (standardized_structured(p) - ref["ate_pop"]) / ref["eif_se_n"]
                summary["structured_only_bias_se"] = round(float(sd), 8)
                if spec.null:
                    require(abs(sd) > 8, "structured null severity")
        if spec.null:
            require(abs(ref["naive_bias_pop"]) > 8 * ref["eif_se_n"], "naive null severity")
        if spec.family == "repletion":
            summary["missing_fraction"] = round(float(mixture_check(p)), 8)
        if spec.family in paired:
            paired[spec.family].append(p)
        if not ref["overlap_gap"]:
            require(np.all((p.e >= 0.07) & (p.e <= 0.93)), "overlap")
        for draw in range(5):
            s, t = law.sample_draw(draw)
            factual_checks(s, t, law)
            check_truth(t, ref, p, spec)
            clinical = replay(
                s, t, p, spec, checked_streams(r7, spec, key, draw, states), r7._EDGES
            )
            reversal(r7, s, t, spec, p, draw)
            query_independence(law, s, t, draw)
            if draw == 0:
                redraw(r7, p, spec, s, t)
                if spec.partial:
                    alternatives = [indistinguishable_worlds(r7, p, spec, s, t, d) for d in (-1, 1)]
                    require(alternatives[0] < 0 < alternatives[1], "sign ambiguity")
                    summary["alternative_ates"] = np.round(alternatives, 8).tolist()
                    summary["bounds"] = np.round(t.metadata["manski_ate_bounds"], 8).tolist()
            rec = record(s, t)
            for split in ("ctx", "q"):
                rec[split]["clinical_state"] = clinical[split]
            s2, t2 = law.sample_draw(draw)
            require(
                s2.input_digest() == rec["original"] and fingerprint(asdict(t2)) == rec["truth"],
                "regeneration",
            )
            heldout.append(rec)
        print(
            spec.law_id,
            json.dumps(summary, sort_keys=True, allow_nan=False),
            flush=True,
        )
    pairs(paired)
    dev = public_inputs()
    collision_check(heldout + dev)
    print(
        "R7 studies, development studies, reserved RNG states",
        len(heldout),
        len(dev),
        len(states),
    )
    expected = {
        "original": "237f14f1d1d175a52c178547fbefe3afc6f371b645046fdb9d98228f96b4d5d0",
        "anonymous": "d6633f9be68fa223b8dcf1fcd5eb4e145646e5eb9be1b217c38891fd3aba05b0",
        "truth": "7019a6784d385e4a654574e9d7dcbd03df8e9f010ea74a95f85e0791fbd8e441",
    }
    for k, target in expected.items():
        observed = fingerprint(sorted(rec[k] for rec in heldout))
        require(observed == target, ("changed roster", k, observed))
        print(k, observed)
    ordered = hashlib.sha256(b"".join(bytes.fromhex(r["anonymous"]) for r in heldout)).hexdigest()
    require(
        ordered == "54116b6aff8d76e804175083f1b81a7e87f69e472641ebf3c2066943727ab7b5",
        "changed ordered inputs",
    )
    print("ordered anonymous bytes", ordered)


if __name__ == "__main__":
    audit()
